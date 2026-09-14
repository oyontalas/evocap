"""Purpose:
Back-project every pixel under a segmentation mask (given its depth map) to a 3D point cloud in the robot base frame.

Usage:
skill = MaskToWorldPoints(); skill(mask, depth_map)

Examples:
>>> skill = MaskToWorldPoints()  # the underlying tool is auto-wired in for you
>>> skill(...)  # same args/return as the wrapped tool

Tests:
Thin pass-through wrapper: correctness is exactly the underlying atomic tool's correctness, verified separately (see evocap/README.md's 'Perception services' section for each service's own verification).
"""

# kind=code level=1 status=stable dependencies=['mask_to_world_points']

class MaskToWorldPoints:
    """Back-project every pixel under a segmentation mask (given its depth map) to a 3D point cloud in the robot base frame."""

    def __init__(self, mask_to_world_points):
        self.mask_to_world_points = mask_to_world_points

    def __call__(self, *args, **kwargs):
        return self.mask_to_world_points(*args, **kwargs)


SKILL_CLASS = MaskToWorldPoints
