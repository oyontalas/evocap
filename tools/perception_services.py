"""Perception atomic tools: segmentation, depth estimation, and image/video
captioning, each running as a service in a separate process (own venv/GPU
requirements) and exposed here as thin HTTP-client atomic tools -- the same
skill-level interface as the control atomic tools, not a separate category.

Every function in this module is a thin HTTP client against a perception
service running in a *separate* process. Wrapping the *client* -- not the
model -- as the atomic tool is what keeps this platform-agnostic: swapping
SAM3 for a different segmentation backend later only means restarting the
service behind the same URL, with zero Executor/Evolver/skill code changes
(exactly the same indirection ``ToolRegistry`` already gives the privileged
control tools, see ``evocap/tools/base.py``'s module docstring).

Because the local GPU here only has 24GB VRAM, these services are meant to
be started one at a time to verify/use a given tool, not all held resident
simultaneously -- see ``evocap/README.md``'s "Perception services" section
for the exact launch command for each.

Registered here as their own :class:`~tools.base.ToolRegistry` via
:func:`build_perception_tool_registry`; combine with a platform's control
registry via :meth:`ToolRegistry.merge` (e.g.
``build_privileged_tool_registry(env).merge(build_perception_tool_registry())``)
-- callers only opt into requiring a live perception service when they
actually need one, so ordinary training/ablation runs are unaffected.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from tools.base import ToolRegistry

_segment_fn = None
_depth_fn = None
_caption_image_fn = None
_caption_video_fn = None


def _get_segment_fn():
    global _segment_fn
    if _segment_fn is None:
        from integrations.vision.sam3 import init_sam3

        _segment_fn = init_sam3()
    return _segment_fn


def segment_object(image: np.ndarray, text_prompt: str) -> dict[str, Any]:
    """Locate an object in an RGB image by natural-language description,
    using the SAM3 segmentation service (must already be running -- see
    ``evocap/README.md``, "Perception services": ``launch_sam3_server.py``).

    Args:
        image: HxWx3 uint8 RGB image, e.g. from a camera-capture tool.
        text_prompt: natural-language description, e.g. "red cube".

    Returns:
        dict with keys ``mask`` (HxW bool array or None), ``box``
        ([x1, y1, x2, y2] pixel coords or None), ``score`` (confidence,
        0.0 if nothing found or the service is unreachable), and
        ``pixel_center`` ((x, y) pixel coords of the mask centroid, or None).

    Example:
        >>> result = segment_object(rgb_image, "red cube")
        >>> if result["score"] > 0.3:
        ...     px, py = result["pixel_center"]
    """
    results = _get_segment_fn()(image, text_prompt)
    if not results:
        return {"mask": None, "box": None, "score": 0.0, "pixel_center": None}
    best = results[0]  # server already sorts by score, descending
    ys, xs = np.nonzero(best["mask"])
    pixel_center = (float(xs.mean()), float(ys.mean())) if len(xs) else None
    return {"mask": best["mask"], "box": best["box"], "score": best["score"], "pixel_center": pixel_center}


def _get_depth_fn():
    global _depth_fn
    if _depth_fn is None:
        from integrations.vision.depth_anything3 import init_depth_anything3

        _depth_fn = init_depth_anything3()
    return _depth_fn


def estimate_depth(image: np.ndarray) -> np.ndarray:
    """Estimate a per-pixel metric depth map for an RGB image, using the
    Depth Anything 3 service (must already be running -- see
    ``evocap/README.md``, "Perception services": ``launch_da3_server.py``).

    Args:
        image: HxWx3 uint8 RGB image, e.g. from a camera-capture tool.

    Returns:
        HxW float32 array of estimated depth in meters. All-zero (same H, W)
        if the service is unreachable.

    Example:
        >>> depth = estimate_depth(rgb_image)
        >>> object_depth = depth[int(pixel_y), int(pixel_x)]
    """
    return _get_depth_fn()(image)


def _get_caption_image_fn():
    global _caption_image_fn
    if _caption_image_fn is None:
        from integrations.vision.captioning import init_image_captioner

        _caption_image_fn = init_image_captioner()
    return _caption_image_fn


def caption_image(image: np.ndarray, question: str = "Describe this image.") -> str:
    """Ask a vision-language model to describe/answer a question about an
    RGB image, using the captioning service (must already be running --
    see ``evocap/README.md``, "Perception services": ``launch_caption_server.py``).

    Args:
        image: HxWx3 uint8 RGB image.
        question: prompt/question for the VLM, e.g. "What color is the cube
            closest to the robot gripper?".

    Returns:
        The model's text response (empty string if the service is
        unreachable).
    """
    return _get_caption_image_fn()(image, question)


def _get_caption_video_fn():
    global _caption_video_fn
    if _caption_video_fn is None:
        from integrations.vision.captioning import init_video_captioner

        _caption_video_fn = init_video_captioner()
    return _caption_video_fn


def caption_video(frames: list[np.ndarray], question: str = "Describe what happens in this video.") -> str:
    """Ask a vision-language model to describe/answer a question about a
    short sequence of RGB frames, using the same captioning service as
    :func:`caption_image` (Qwen3.5-2B supports both image and video inputs).

    Args:
        frames: list of HxWx3 uint8 RGB frames, in temporal order.
        question: prompt/question for the VLM.

    Returns:
        The model's text response (empty string if the service is
        unreachable).
    """
    return _get_caption_video_fn()(frames, question)


def build_perception_tool_registry(*, include: tuple[str, ...] = ("segment_object", "estimate_depth")) -> ToolRegistry:
    """All atomic perception-service tools, as a standalone
    :class:`ToolRegistry` meant to be :meth:`ToolRegistry.merge`-ed with a
    platform's control-tool registry.

    ``include`` defaults to just SAM3 + DA3 (the two services verified end
    to end against real weights in this repo, see README) so importing this
    module doesn't implicitly require the captioning service to be running
    too; pass e.g. ``include=("segment_object", "estimate_depth",
    "caption_image", "caption_video")`` once that service is also up.
    """
    all_tools: dict[str, Any] = {
        "segment_object": segment_object,
        "estimate_depth": estimate_depth,
        "caption_image": caption_image,
        "caption_video": caption_video,
    }
    registry = ToolRegistry()
    for name in include:
        registry.register(all_tools[name])
    return registry


__all__ = [
    "segment_object",
    "estimate_depth",
    "caption_image",
    "caption_video",
    "build_perception_tool_registry",
]
