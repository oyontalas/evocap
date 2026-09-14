"""Purpose:
Get every object's pose (movable and fixed) in the scene at once, using privileged ground-truth simulator state -- use this to disambiguate a target described only by its spatial relation to other objects (e.g. 'the bowl between the plate and the ramekin').

Usage:
skill = GetAllObjectPoses(); poses = skill()  # {name: (pos, quat_wxyz)}

Examples:
>>> skill = GetAllObjectPoses()  # the underlying tool is auto-wired in for you
>>> skill(...)  # same args/return as the wrapped tool

Tests:
Thin pass-through wrapper: correctness is exactly the underlying privileged atomic tool's correctness (ground-truth simulator state, no perception in the loop).
"""

# kind=code level=1 status=stable dependencies=['get_all_object_poses']

class GetAllObjectPoses:
    """Get every object's pose (movable and fixed) in the scene at once, using privileged ground-truth simulator state -- use this to disambiguate a target described only by its spatial relation to other objects (e.g. 'the bowl between the plate and the ramekin')."""

    def __init__(self, get_all_object_poses):
        self.get_all_object_poses = get_all_object_poses

    def __call__(self, *args, **kwargs):
        return self.get_all_object_poses(*args, **kwargs)


SKILL_CLASS = GetAllObjectPoses
