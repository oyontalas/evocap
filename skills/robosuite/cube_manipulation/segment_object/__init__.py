"""Purpose:
Locate an object in an RGB image by natural-language description (SAM3 client skill).

Usage:
skill = SegmentObject(); skill(image, "red cube")

Examples:
>>> skill = SegmentObject()  # the underlying tool is auto-wired in for you
>>> skill(...)  # same args/return as the wrapped tool

Tests:
Thin pass-through wrapper: correctness is exactly the underlying atomic tool's correctness, verified separately (see evocap/README.md's 'Perception services' section for each service's own verification).
"""

# kind=code level=1 status=stable dependencies=['segment_object']

class SegmentObject:
    """Locate an object in an RGB image by natural-language description (SAM3 client skill)."""

    def __init__(self, segment_object):
        self.segment_object = segment_object

    def __call__(self, *args, **kwargs):
        return self.segment_object(*args, **kwargs)


SKILL_CLASS = SegmentObject
