"""Purpose:
Render the current frame from a simulator camera as an RGB image.

Usage:
skill = CaptureCameraImage(capture_camera_image=<atomic tool>); skill()

Examples:
>>> skill = CaptureCameraImage(capture_camera_image=<the atomic tool callable>)
>>> skill(...)  # same args/return as the atomic 'capture_camera_image' tool

Tests:
Thin pass-through wrapper: correctness is exactly the underlying atomic tool's correctness, verified separately (see evocap/README.md's 'Perception services' section for each service's own verification).
"""

# level=1 status=stable dependencies=['capture_camera_image']

class CaptureCameraImage:
    """Render the current frame from a simulator camera as an RGB image."""

    def __init__(self, capture_camera_image):
        self.capture_camera_image = capture_camera_image

    def __call__(self, *args, **kwargs):
        return self.capture_camera_image(*args, **kwargs)


SKILL_CLASS = CaptureCameraImage
