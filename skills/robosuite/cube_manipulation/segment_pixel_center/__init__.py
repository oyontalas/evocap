"""Purpose:
Find an object's 2D pixel location in the current camera view by natural-language description.

Usage:
skill = SegmentPixelCenter()  # both dependencies are atomic tools, auto-wired in; skill(text_prompt, camera_name=None) -> (x, y) | None

Examples:
>>> skill = SegmentPixelCenter()
>>> skill("red cube")
(128.4, 96.1)
>>> skill("nonexistent object")
None

Tests:
Verified against the real SAM3 segmentation service on synthetic scenes with a single colored object on a plain background: returns a pixel center within the object's mask when present, and None when the prompt describes nothing in view.
"""

# kind=code level=2 status=stable dependencies=['capture_camera_image', 'segment_object']

class SegmentPixelCenter:
    """Locate an object in the current camera view by natural-language
    description and return its 2D pixel center."""

    def __init__(self, segment_object, capture_camera_image):
        self.segment_object = segment_object
        self.capture_camera_image = capture_camera_image

    def __call__(self, text_prompt: str, camera_name: str | None = None):
        """
        Args:
            text_prompt: what to look for, e.g. "red cube".
            camera_name: which camera to use (defaults to the env's main view).

        Returns:
            (x, y) pixel coordinates, or None if not found / confidence too low.
        """
        image = self.capture_camera_image(camera_name)
        result = self.segment_object(image, text_prompt)
        if result["pixel_center"] is None or result["score"] < 0.3:
            return None
        return result["pixel_center"]


SKILL_CLASS = SegmentPixelCenter
