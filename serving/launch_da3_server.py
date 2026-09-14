"""Depth Anything 3 (monocular) FastAPI service.

Standalone script -- run with a Python environment that has ``torch`` +
``depth_anything_3`` installed (this machine's local ``vllm`` conda env
already does; see ``evocap/README.md``'s "Perception services" section),
*not* necessarily evocap's own venv. Lives in ``evocap/serving/`` (outside
the ``evocap.evocap`` core package) since it references an absolute,
machine-specific weights path.

    /home/ubuntu/anaconda3/envs/vllm/bin/python evocap/serving/launch_da3_server.py

The model loads once at startup and stays resident; each ``/depth`` request
just runs inference on the given image and returns a base64-encoded float32
depth map. Client-side: ``integrations.vision.depth_anything3``.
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

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

_MODEL: Any | None = None
_DEVICE: str = "cuda"
_GPU_SEMAPHORE = asyncio.Semaphore(1)  # serialize GPU access, avoid concurrent-inference OOM

# This machine's convention: weights pre-downloaded to a shared ``dl/`` cache
# at the workspace root, sibling of this repo (see README) -- avoids a
# network fetch every time the service restarts. Falls back to the
# Hugging Face repo id (which ``from_pretrained`` will download) if absent.
_DEFAULT_LOCAL_WEIGHTS = Path(__file__).resolve().parents[2] / "dl" / "depth-anything" / "DA3MONO-LARGE"
_DEFAULT_HF_REPO = "depth-anything/DA3MONO-LARGE"


async def _run_on_gpu(fn, *args, **kwargs):
    async with _GPU_SEMAPHORE:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, functools.partial(fn, *args, **kwargs))


def _decode_image(base64_str: str) -> Image.Image:
    try:
        return Image.open(io.BytesIO(base64.b64decode(base64_str))).convert("RGB")
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Invalid image data: {e}")


def _encode_array(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode("utf-8")


class DepthRequest(BaseModel):
    image_base64: str


class DepthResponse(BaseModel):
    depth_base64: str
    shape: list[int]  # [H, W]
    dtype: str


def _do_depth(pil_image: Image.Image) -> DepthResponse:
    arr = np.array(pil_image)
    prediction = _MODEL.inference([arr])
    depth = prediction.depth[0].astype(np.float32)  # [H, W]
    return DepthResponse(depth_base64=_encode_array(depth), shape=list(depth.shape), dtype=str(depth.dtype))


@app.post("/depth", response_model=DepthResponse)
async def depth(req: DepthRequest):
    if _MODEL is None:
        raise HTTPException(status_code=503, detail="Model not initialized")
    pil_image = _decode_image(req.image_base64)
    try:
        return await _run_on_gpu(_do_depth, pil_image)
    except Exception as e:  # noqa: BLE001
        logger.error(f"Inference failed: {e}")
        raise HTTPException(status_code=500, detail=f"Inference failed: {e}")


def main(
    device: str = "cuda",
    port: int = 8115,
    host: str = "127.0.0.1",
    model_dir: str | None = None,
):
    """Start the Depth Anything 3 (monocular) depth-estimation server.

    Args:
        device: CUDA device (e.g. "cuda", "cuda:0").
        port: Port to serve on.
        host: Bind host.
        model_dir: Local directory or HF repo id to load
            (``DepthAnything3.from_pretrained``). If None, uses the local
            ``dl/depth-anything/DA3MONO-LARGE`` cache if present, else falls
            back to downloading ``depth-anything/DA3MONO-LARGE`` from HF.
    """
    global _MODEL, _DEVICE
    _DEVICE = device

    if torch.cuda.is_available() and "cuda" in device:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        device_idx = int(device.split(":")[-1]) if ":" in device else 0
        torch.cuda.set_device(device_idx)

    resolved = model_dir
    if resolved is None:
        resolved = str(_DEFAULT_LOCAL_WEIGHTS) if _DEFAULT_LOCAL_WEIGHTS.exists() else _DEFAULT_HF_REPO
    logger.info(f"Loading Depth Anything 3 (monocular) from: {resolved}")

    from depth_anything_3.api import DepthAnything3

    _MODEL = DepthAnything3.from_pretrained(resolved).to(device)
    logger.info(f"DA3 model loaded on {device}. Starting server...")
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--port", type=int, default=8115)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--model-dir", default=None)
    args = parser.parse_args()
    main(device=args.device, port=args.port, host=args.host, model_dir=args.model_dir)
