"""Purpose:
Get one object's pose (position, orientation) from a natural-language/scene-object-name description, using privileged ground-truth simulator state.

Usage:
skill = GetObjectPose(); pos, quat_wxyz = skill("alphabet_soup")

Examples:
>>> skill = GetObjectPose()  # the underlying tool is auto-wired in for you
>>> skill(...)  # same args/return as the wrapped tool

Tests:
Thin pass-through wrapper: correctness is exactly the underlying privileged atomic tool's correctness (ground-truth simulator state, no perception in the loop).
"""

# kind=code level=1 status=stable dependencies=['get_object_pose']

class GetObjectPose:
    """Get one object's pose (position, orientation) from a natural-language/scene-object-name description, using privileged ground-truth simulator state."""

    def __init__(self, get_object_pose):
        self.get_object_pose = get_object_pose

    def __call__(self, *args, **kwargs):
        return self.get_object_pose(*args, **kwargs)


SKILL_CLASS = GetObjectPose
