"""Purpose:
Get an object's pose (position, orientation, extent) from a natural-language description, using privileged ground-truth simulator state.

Usage:
skill = GetObjectPose(get_object_pose=<atomic tool>); pos, quat, extent = skill("red cube", return_bbox_extent=True)

Examples:
>>> skill = GetObjectPose(get_object_pose=<the atomic tool callable>)
>>> skill(...)  # same args/return as the atomic 'get_object_pose' tool

Tests:
Thin pass-through wrapper: correctness is exactly the underlying atomic tool's correctness, verified separately (see evocap/README.md's 'Perception services' section for each service's own verification).
"""

# level=1 status=stable dependencies=['get_object_pose']

class GetObjectPose:
    """Get an object's pose (position, orientation, extent) from a natural-language description, using privileged ground-truth simulator state."""

    def __init__(self, get_object_pose):
        self.get_object_pose = get_object_pose

    def __call__(self, *args, **kwargs):
        return self.get_object_pose(*args, **kwargs)


SKILL_CLASS = GetObjectPose
