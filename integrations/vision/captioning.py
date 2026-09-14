"""Qwen3.5-2B image/video captioning integration via FastAPI service.

Thin HTTP client -- the model itself runs in a separate process (see
``evocap/serving/launch_caption_server.py``, launched with a Python
environment that actually has ``torch``/``transformers`` installed).
Mirrors ``integrations.vision.sam3``'s client-only pattern.
"""

from __future__ import annotations

import base64
import io
from typing import Any, Callable

import numpy as np
from PIL import Image

from utils.serve_utils import post_with_retries

SERVICE_URL = "http://127.0.0.1:8117"


def _encode_image(image: np.ndarray | Image.Image) -> str:
    if isinstance(image, np.ndarray):
        image_u8 = np.clip(image, 0, 255).astype(np.uint8) if image.dtype != np.uint8 else image
        pil_image = Image.fromarray(image_u8).convert("RGB")
    else:
        pil_image = image
    buffered = io.BytesIO()
    pil_image.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode("utf-8")


def _caption(images: list[np.ndarray | Image.Image], question: str, max_tokens: int) -> str:
    payload = {
        "images_base64": [_encode_image(im) for im in images],
        "question": question,
        "max_tokens": max_tokens,
    }
    try:
        resp: dict[str, Any] = post_with_retries(f"{SERVICE_URL}/caption", payload, timeout_seconds=180.0)
    except Exception as e:  # noqa: BLE001
        print(f"Failed to communicate with captioning service at {SERVICE_URL}: {e}")
        return ""
    return str(resp.get("text", ""))


def init_image_captioner(max_tokens: int = 512) -> Callable[[np.ndarray | Image.Image, str], str]:
    """Initialize an image-captioning client.

    Returns a callable ``caption_fn(image, question="Describe this image.") -> str``.
    """

    def caption_fn(image: np.ndarray | Image.Image, question: str = "Describe this image.") -> str:
        return _caption([image], question, max_tokens)

    return caption_fn


def init_video_captioner(max_tokens: int = 512, max_frames: int = 8) -> Callable[[list, str], str]:
    """Initialize a video-captioning client.

    Returns a callable ``caption_fn(frames, question=...) -> str``. Qwen3.5
    has no dedicated video encoder here, so ``frames`` (a list of RGB
    images, in temporal order) is treated as a multi-image prompt --
    ``max_frames`` uniformly subsamples longer sequences to bound prompt
    length/latency.
    """

    def caption_fn(frames: list, question: str = "Describe what happens in this video.") -> str:
        if not frames:
            return ""
        if len(frames) > max_frames:
            idx = np.linspace(0, len(frames) - 1, max_frames).round().astype(int)
            frames = [frames[i] for i in idx]
        return _caption(frames, question, max_tokens)

    return caption_fn


__all__ = ["init_image_captioner", "init_video_captioner", "SERVICE_URL"]
