"""Depth Anything 3 (monocular) integration via FastAPI service.

Thin HTTP client -- the model itself runs in a separate process (see
``evocap/serving/launch_da3_server.py``, launched with a Python environment
that actually has ``torch``/``depth_anything_3`` installed). Mirrors
``integrations.vision.sam3``'s client-only pattern.
"""

from __future__ import annotations

import base64
import io
from typing import Any, Callable

import numpy as np
from PIL import Image

from utils.serve_utils import post_with_retries

SERVICE_URL = "http://127.0.0.1:8115"


def _encode_image(image: np.ndarray | Image.Image) -> str:
    if isinstance(image, np.ndarray):
        image_u8 = np.clip(image, 0, 255).astype(np.uint8) if image.dtype != np.uint8 else image
        pil_image = Image.fromarray(image_u8).convert("RGB")
    else:
        pil_image = image
    buffered = io.BytesIO()
    pil_image.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode("utf-8")


def _decode_array(data_b64: str, shape: tuple[int, ...], dtype=np.float32) -> np.ndarray:
    return np.frombuffer(base64.b64decode(data_b64), dtype=dtype).reshape(shape)


def init_depth_anything3(device: str = "cuda") -> Callable[[np.ndarray | Image.Image], np.ndarray]:
    """Initialize a Depth Anything 3 (monocular) depth-estimation client.

    Returns a callable ``depth_fn(image) -> np.ndarray`` (HxW float32).

    Note: ``device`` is ignored in client mode (the service owns the GPU).
    """

    def depth_fn(image: np.ndarray | Image.Image) -> np.ndarray:
        encoded_image = _encode_image(image)
        try:
            resp: dict[str, Any] = post_with_retries(f"{SERVICE_URL}/depth", {"image_base64": encoded_image})
        except Exception as e:  # noqa: BLE001
            print(f"Failed to communicate with Depth Anything 3 service at {SERVICE_URL}: {e}")
            h, w = (image.shape[:2] if isinstance(image, np.ndarray) else (image.height, image.width))
            return np.zeros((h, w), dtype=np.float32)
        shape = tuple(resp["shape"])
        return _decode_array(resp["depth_base64"], shape, dtype=np.float32)

    return depth_fn


__all__ = ["init_depth_anything3", "SERVICE_URL"]
