"""Purpose:
Segment an object by natural-language description and back-project its full mask to a 3D point cloud in the robot base frame.

Usage:
skill = LocalizeObjectPointCloud(segment_object=..., capture_camera_image=..., capture_camera_depth=..., mask_to_world_points=...); skill(text_prompt, camera_name=None) -> np.ndarray[N, 3]

Examples:
>>> localize_object_point_cloud("red cube").shape
(842, 3)  # one row per masked pixel
>>> localize_object_point_cloud("nonexistent object").shape
(0, 3)

Tests:
Verified against the real SAM3 segmentation service + Robosuite ground-truth depth: every masked pixel back-projects to a point near the object's true surface; empty (N == 0) when the prompt describes nothing in view.
"""

# level=2 status=stable dependencies=['capture_camera_depth', 'capture_camera_image', 'mask_to_world_points', 'segment_object']

class LocalizeObjectPointCloud:
    """Segment an object by natural-language description and back-project
    its *entire* mask (not just one pixel) to a 3D point cloud in the
    robot base frame -- the "mask -> per-pixel depth -> point cloud" step
    cap-x's own get_object_pose/sample_grasp_pose use, reimplemented here
    with no dependency on any cap-x code/class."""

    def __init__(self, segment_object, capture_camera_image, capture_camera_depth, mask_to_world_points):
        self.segment_object = segment_object
        self.capture_camera_image = capture_camera_image
        self.capture_camera_depth = capture_camera_depth
        self.mask_to_world_points = mask_to_world_points

    def __call__(self, text_prompt: str, camera_name: str | None = None):
        """
        Args:
            text_prompt: what to look for, e.g. "red cube".
            camera_name: which camera to use (defaults to the env's main view).

        Returns:
            (N, 3) array of robot-base-frame points; N == 0 if not found or
            confidence too low.
        """
        import numpy as np

        image = self.capture_camera_image(camera_name)
        result = self.segment_object(image, text_prompt)
        if result["mask"] is None or result["score"] < 0.3:
            return np.zeros((0, 3), dtype=np.float64)
        depth_map = self.capture_camera_depth(camera_name)
        return self.mask_to_world_points(result["mask"], depth_map, camera_name)


SKILL_CLASS = LocalizeObjectPointCloud
