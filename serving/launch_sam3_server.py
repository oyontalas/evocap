"""SAM3 text-prompted segmentation FastAPI service.

Standalone script -- run with a Python environment that has the ``sam3``
package + ``torch`` installed (this machine's local ``vllm`` conda env
already can import both, see ``evocap/README.md``'s "Perception services"
section), *not* necessarily evocap's own venv. Lives in ``evocap/serving/``
(outside the ``evocap.evocap`` core package) since it references an
absolute, machine-specific weights path -- ``selfcap/checkpoints/sam3/sam3.pt``
referenced directly, never copied into this repo.

    /home/ubuntu/anaconda3/envs/vllm/bin/python evocap/serving/launch_sam3_server.py

The model loads once at startup and stays resident; each ``/segment``
request runs one text-prompted inference on the given image and returns the
predicted masks/boxes/scores, sorted by score descending. Client-side:
``integrations.vision.sam3``.

This only borrows the ``sam3`` package's own public model-building API
(``sam3.model_builder.build_sam3_image_model``, ``sam3.model.sam3_image_processor.Sam3Processor``)
-- not any of cap-x's serving code/class hierarchy.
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
_PROCESSOR: Any | None = None
_DEVICE: str = "cuda"
_GPU_SEMAPHORE = asyncio.Semaphore(1)  # serialize GPU access, avoid concurrent-inference OOM

# This machine's convention: reference selfcap's already-downloaded SAM3
# checkpoint directly by absolute path -- never copied into this repo.
# Falls back to a HuggingFace download if absent.
_DEFAULT_LOCAL_CHECKPOINT = Path("/mnt/zt-2t-2/talasi/projects/cap/selfcap/checkpoints/sam3/sam3.pt")


async def _run_on_gpu(fn, *args, **kwargs):
    async with _GPU_SEMAPHORE:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, functools.partial(fn, *args, **kwargs))


def _decode_image(base64_str: str) -> Image.Image:
    try:
        return Image.open(io.BytesIO(base64.b64decode(base64_str))).convert("RGB")
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Invalid image data: {e}")


def _to_numpy(tensor: Any) -> np.ndarray:
    if hasattr(tensor, "detach"):
        t = tensor.detach().cpu()
        if t.dtype == torch.bfloat16:
            t = t.float()
        return t.numpy()
    return np.asarray(tensor)


def _encode_mask(mask: np.ndarray) -> str:
    return base64.b64encode(mask.astype(np.uint8).tobytes()).decode("utf-8")


class SegmentRequest(BaseModel):
    image_base64: str
    text_prompt: str


class MaskData(BaseModel):
    mask_base64: str
    shape: list[int]  # [H, W]
    box: list[float]  # [x1, y1, x2, y2]
    score: float
    label: str


class SegmentResponse(BaseModel):
    results: list[MaskData]


def _do_segment(pil_image: Image.Image, text_prompt: str) -> SegmentResponse:
    device_type = "cuda" if "cuda" in _DEVICE else "cpu"
    with torch.autocast(device_type, dtype=torch.bfloat16):
        state = _PROCESSOR.set_image(pil_image)
        output = _PROCESSOR.set_text_prompt(state=state, prompt=text_prompt)

    masks = output.get("masks")
    boxes = output.get("boxes")
    scores = output.get("scores")
    if masks is None or boxes is None or scores is None:
        return SegmentResponse(results=[])

    masks_np = _to_numpy(masks)
    if masks_np.ndim == 4 and masks_np.shape[1] == 1:
        masks_np = masks_np.squeeze(1)  # (N, 1, H, W) -> (N, H, W)
    boxes_np = _to_numpy(boxes)
    scores_np = _to_numpy(scores)

    results = [
        MaskData(
            mask_base64=_encode_mask(masks_np[i] > 0),
            shape=list(masks_np[i].shape),
            box=boxes_np[i].tolist(),
            score=float(scores_np[i]),
            label=text_prompt,
        )
        for i in range(len(scores_np))
    ]
    results.sort(key=lambda r: r.score, reverse=True)
    return SegmentResponse(results=results)


@app.post("/segment", response_model=SegmentResponse)
async def segment(req: SegmentRequest):
    if _PROCESSOR is None:
        raise HTTPException(status_code=503, detail="Model not initialized")
    pil_image = _decode_image(req.image_base64)
    try:
        return await _run_on_gpu(_do_segment, pil_image, req.text_prompt)
    except Exception as e:  # noqa: BLE001
        logger.error(f"Inference failed: {e}")
        raise HTTPException(status_code=500, detail=f"Inference failed: {e}")


def main(device: str = "cuda", port: int = 8114, host: str = "127.0.0.1", checkpoint_path: str | None = None):
    """Start the SAM3 text-prompted segmentation server.

    Args:
        device: CUDA device (e.g. "cuda", "cuda:0").
        port: Port to serve on.
        host: Bind host.
        checkpoint_path: Local ``sam3.pt`` path. If None, uses
            ``selfcap/checkpoints/sam3/sam3.pt`` if present, else falls back
            to a HuggingFace download (``facebook/sam3``).
    """
    global _MODEL, _PROCESSOR, _DEVICE
    _DEVICE = device

    if torch.cuda.is_available() and "cuda" in device:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        device_idx = int(device.split(":")[-1]) if ":" in device else 0
        torch.cuda.set_device(device_idx)

    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor

    resolved_checkpoint = checkpoint_path or (str(_DEFAULT_LOCAL_CHECKPOINT) if _DEFAULT_LOCAL_CHECKPOINT.exists() else None)
    logger.info(f"Loading SAM3 from: {resolved_checkpoint or 'HuggingFace facebook/sam3 (download)'}")
    if resolved_checkpoint is not None:
        _MODEL = build_sam3_image_model(enable_inst_interactivity=False, checkpoint_path=resolved_checkpoint, load_from_HF=False)
    else:
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(repo_id="facebook/sam3", filename="sam3.pt")
        _MODEL = build_sam3_image_model(enable_inst_interactivity=False, checkpoint_path=downloaded, load_from_HF=False)

    _MODEL = _MODEL.to(device)
    _PROCESSOR = Sam3Processor(_MODEL, device=device, confidence_threshold=0.0)
    logger.info(f"SAM3 model loaded on {device}. Starting server...")
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--port", type=int, default=8114)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--checkpoint-path", default=None)
    args = parser.parse_args()
    main(device=args.device, port=args.port, host=args.host, checkpoint_path=args.checkpoint_path)
