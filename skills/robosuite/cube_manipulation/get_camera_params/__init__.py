"""Purpose:
Read a simulator camera's intrinsics and world-frame pose.

Usage:
skill = GetCameraParams(); skill()

Examples:
>>> skill = GetCameraParams()  # the underlying tool is auto-wired in for you
>>> skill(...)  # same args/return as the wrapped tool

Tests:
Thin pass-through wrapper: correctness is exactly the underlying atomic tool's correctness, verified separately (see evocap/README.md's 'Perception services' section for each service's own verification).
"""

# kind=code level=1 status=stable dependencies=['get_camera_params']

class GetCameraParams:
    """Read a simulator camera's intrinsics and world-frame pose."""

    def __init__(self, get_camera_params):
        self.get_camera_params = get_camera_params

    def __call__(self, *args, **kwargs):
        return self.get_camera_params(*args, **kwargs)


SKILL_CLASS = GetCameraParams
