"""Purpose:
Ask a vision-language model to describe/answer a question about a short RGB frame sequence.

Usage:
skill = CaptionVideo(caption_video=<atomic tool>); skill(frames, "What happened?")

Examples:
>>> skill = CaptionVideo(caption_video=<the atomic tool callable>)
>>> skill(...)  # same args/return as the atomic 'caption_video' tool

Tests:
Thin pass-through wrapper: correctness is exactly the underlying atomic tool's correctness, verified separately (see evocap/README.md's 'Perception services' section for each service's own verification).
"""

# level=1 status=stable dependencies=['caption_video']

class CaptionVideo:
    """Ask a vision-language model to describe/answer a question about a short RGB frame sequence."""

    def __init__(self, caption_video):
        self.caption_video = caption_video

    def __call__(self, *args, **kwargs):
        return self.caption_video(*args, **kwargs)


SKILL_CLASS = CaptionVideo
