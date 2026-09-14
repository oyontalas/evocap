"""Purpose:
Back-project one pixel (given its depth map) to a 3D point in the robot base frame.

Usage:
skill = PixelToWorldPoint(pixel_to_world_point=<atomic tool>); skill((120.0, 84.0), depth_map)

Examples:
>>> skill = PixelToWorldPoint(pixel_to_world_point=<the atomic tool callable>)
>>> skill(...)  # same args/return as the atomic 'pixel_to_world_point' tool

Tests:
Thin pass-through wrapper: correctness is exactly the underlying atomic tool's correctness, verified separately (see evocap/README.md's 'Perception services' section for each service's own verification).
"""

# level=1 status=stable dependencies=['pixel_to_world_point']

class PixelToWorldPoint:
    """Back-project one pixel (given its depth map) to a 3D point in the robot base frame."""

    def __init__(self, pixel_to_world_point):
        self.pixel_to_world_point = pixel_to_world_point

    def __call__(self, *args, **kwargs):
        return self.pixel_to_world_point(*args, **kwargs)


SKILL_CLASS = PixelToWorldPoint
