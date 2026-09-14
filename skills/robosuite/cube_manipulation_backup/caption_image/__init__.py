"""Purpose:
Ask a vision-language model to describe/answer a question about an RGB image (Qwen3.5-2B client skill).

Usage:
skill = CaptionImage(caption_image=<atomic tool>); skill(image, "What color is the cube?")

Examples:
>>> skill = CaptionImage(caption_image=<the atomic tool callable>)
>>> skill(...)  # same args/return as the atomic 'caption_image' tool

Tests:
Thin pass-through wrapper: correctness is exactly the underlying atomic tool's correctness, verified separately (see evocap/README.md's 'Perception services' section for each service's own verification).
"""

# level=1 status=stable dependencies=['caption_image']

class CaptionImage:
    """Ask a vision-language model to describe/answer a question about an RGB image (Qwen3.5-2B client skill)."""

    def __init__(self, caption_image):
        self.caption_image = caption_image

    def __call__(self, *args, **kwargs):
        return self.caption_image(*args, **kwargs)


SKILL_CLASS = CaptionImage
