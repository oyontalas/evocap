"""Purpose:
Render the current frame's ground-truth metric depth map from a simulator camera.

Usage:
skill = CaptureCameraDepth(); skill()

Examples:
>>> skill = CaptureCameraDepth()  # the underlying tool is auto-wired in for you
>>> skill(...)  # same args/return as the wrapped tool

Tests:
Thin pass-through wrapper: correctness is exactly the underlying atomic tool's correctness, verified separately (see evocap/README.md's 'Perception services' section for each service's own verification).
"""

# kind=code level=1 status=stable dependencies=['capture_camera_depth']

class CaptureCameraDepth:
    """Render the current frame's ground-truth metric depth map from a simulator camera."""

    def __init__(self, capture_camera_depth):
        self.capture_camera_depth = capture_camera_depth

    def __call__(self, *args, **kwargs):
        return self.capture_camera_depth(*args, **kwargs)


SKILL_CLASS = CaptureCameraDepth
