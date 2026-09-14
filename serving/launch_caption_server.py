"""Qwen3.5-2B image/video captioning FastAPI service.

Standalone script -- run with a Python environment that has ``torch`` +
``transformers`` (>= the version supporting the ``qwen3_5`` architecture)
installed; this machine's local ``vllm`` conda env already does (see
``evocap/README.md``'s "Perception services" section), *not* necessarily
evocap's own venv. Uses the plain ``transformers`` backend (proven to work
for this model/GPU combination -- see ``vllm/caption_report.md`` in this
workspace), not vLLM's OpenAI server, since that avoids depending on vLLM
having day-1 support for a brand new model architecture. Lives in
``evocap/serving/`` (outside the ``evocap.evocap`` core package) since it
references an absolute, machine-specific weights path.

    /home/ubuntu/anaconda3/envs/vllm/bin/python evocap/serving/launch_caption_server.py

The model loads once at startup and stays resident (unlike the reference
``vllm/run_transformers.py`` script, which reloads per call -- fine for a
one-shot batch report, wasteful for a service). A single ``/caption``
endpoint handles both image captioning (one frame) and video captioning
(multiple frames, passed as separate image content blocks -- Qwen3.5 has no
dedicated video encoder here, so a short frame sequence is treated as a
multi-image prompt). Client-side: ``integrations.vision.captioning``.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import functools
import io
import logging
from pathlib import Path
from typing import Any

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

_MODEL: Any | None = None
_PROCESSOR: Any | None = None
_GPU_SEMAPHORE = asyncio.Semaphore(1)

_DEFAULT_LOCAL_WEIGHTS = Path(__file__).resolve().parents[2] / "dl" / "Qwen" / "Qwen3.5-2B"
_DEFAULT_HF_REPO = "Qwen/Qwen3.5-2B"


def _ensure_nvrtc_path() -> None:
    """Torch CUDA 13 JIT needs libnvrtc-builtins.so.13.0 discoverable (only
    relevant for the specific torch/cuda build in this workspace's ``vllm``
    conda env; harmless no-op otherwise)."""
    import ctypes
    import os
    import site

    candidates = []
    for sp in site.getsitepackages() + [site.getusersitepackages()]:
        candidates.append(Path(sp) / "nvidia" / "cu13" / "lib")
        candidates.append(Path(sp) / "nvidia" / "cuda_nvrtc" / "lib")
    extras = []
    for p in candidates:
        if not p.is_dir():
            continue
        extras.append(str(p))
        so = p / "libnvrtc-builtins.so.13.0"
        if so.exists():
            try:
                ctypes.CDLL(str(so), mode=ctypes.RTLD_GLOBAL)
            except OSError:
                pass
    if extras:
        cur = os.environ.get("LD_LIBRARY_PATH", "")
        os.environ["LD_LIBRARY_PATH"] = ":".join(extras + ([cur] if cur else []))


_ensure_nvrtc_path()


async def _run_on_gpu(fn, *args, **kwargs):
    async with _GPU_SEMAPHORE:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, functools.partial(fn, *args, **kwargs))


def _decode_image(b64: str) -> Image.Image:
    try:
        return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Invalid image data: {e}")


class CaptionRequest(BaseModel):
    images_base64: list[str]  # 1 frame = image captioning; N frames = video captioning
    question: str = "Describe this image."
    max_tokens: int = 512


class CaptionResponse(BaseModel):
    text: str


def _do_caption(images: list[Image.Image], question: str, max_tokens: int) -> CaptionResponse:
    content = [{"type": "image", "image": im} for im in images] + [{"type": "text", "text": question}]
    messages = [{"role": "user", "content": content}]
    inputs = _PROCESSOR.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=False,  # Qwen3.5-specific kwarg; keep captions terse/fast
    )
    device = next(_MODEL.parameters()).device
    inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
    with torch.inference_mode():
        out = _MODEL.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
    text = _PROCESSOR.decode(out[0][inputs["input_ids"].shape[-1] :], skip_special_tokens=True).strip()
    return CaptionResponse(text=text)


@app.post("/caption", response_model=CaptionResponse)
async def caption(req: CaptionRequest):
    if _MODEL is None or _PROCESSOR is None:
        raise HTTPException(status_code=503, detail="Model not initialized")
    if not req.images_base64:
        raise HTTPException(status_code=400, detail="images_base64 must be non-empty")
    images = [_decode_image(b) for b in req.images_base64]
    try:
        return await _run_on_gpu(_do_caption, images, req.question, req.max_tokens)
    except Exception as e:  # noqa: BLE001
        logger.error(f"Inference failed: {e}")
        raise HTTPException(status_code=500, detail=f"Inference failed: {e}")


def main(
    device: str = "cuda",
    port: int = 8117,
    host: str = "127.0.0.1",
    model_dir: str | None = None,
):
    """Start the Qwen3.5-2B image/video captioning server.

    Args:
        device: CUDA device (e.g. "cuda", "cuda:0").
        port: Port to serve on.
        host: Bind host.
        model_dir: Local directory or HF repo id to load. If None, uses the
            local ``dl/Qwen/Qwen3.5-2B`` cache if present, else falls back
            to downloading ``Qwen/Qwen3.5-2B`` from HF.
    """
    global _MODEL, _PROCESSOR

    from transformers import AutoModelForImageTextToText, AutoProcessor

    resolved = model_dir
    if resolved is None:
        resolved = str(_DEFAULT_LOCAL_WEIGHTS) if _DEFAULT_LOCAL_WEIGHTS.exists() else _DEFAULT_HF_REPO
    logger.info(f"Loading Qwen3.5-2B captioner from: {resolved}")

    _PROCESSOR = AutoProcessor.from_pretrained(resolved, trust_remote_code=True)
    _MODEL = AutoModelForImageTextToText.from_pretrained(
        resolved, dtype=torch.bfloat16, device_map=device, trust_remote_code=True
    )
    logger.info(f"Caption model loaded on {device}. Starting server...")
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--port", type=int, default=8117)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--model-dir", default=None)
    args = parser.parse_args()
    main(device=args.device, port=args.port, host=args.host, model_dir=args.model_dir)
