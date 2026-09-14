"""Purpose:
Read a simulator camera's intrinsics and world-frame pose.

Usage:
skill = GetCameraParams(get_camera_params=<atomic tool>); skill()

Examples:
>>> skill = GetCameraParams(get_camera_params=<the atomic tool callable>)
>>> skill(...)  # same args/return as the atomic 'get_camera_params' tool

Tests:
Thin pass-through wrapper: correctness is exactly the underlying atomic tool's correctness, verified separately (see evocap/README.md's 'Perception services' section for each service's own verification).
"""

# level=1 status=stable dependencies=['get_camera_params']

class GetCameraParams:
    """Read a simulator camera's intrinsics and world-frame pose."""

    def __init__(self, get_camera_params):
        self.get_camera_params = get_camera_params

    def __call__(self, *args, **kwargs):
        return self.get_camera_params(*args, **kwargs)


SKILL_CLASS = GetCameraParams
