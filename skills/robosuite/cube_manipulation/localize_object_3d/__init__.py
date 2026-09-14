"""Purpose:
Find an object's 3D world/robot-base position by natural-language description, for use as a grasp/approach target.

Usage:
skill = LocalizeObject3D(localize_object_point_cloud=LocalizeObjectPointCloud()); skill(text_prompt, camera_name=None) -> np.ndarray[3] | None

Examples:
>>> point_cloud_skill = LocalizeObjectPointCloud()
>>> skill = LocalizeObject3D(localize_object_point_cloud=point_cloud_skill)
>>> skill("red cube")
array([0.56, 0.02, -0.05])  # approx, object center (OBB), not near-surface point
>>> skill("purple ball")  # not in the scene
None

Tests:
Verified end-to-end against the real SAM3 + Robosuite ground-truth-depth stack: the returned 3D point (oriented-bounding-box center of the outlier-filtered point cloud) matches the simulator's known object position within a few centimeters across repeated seeds (see evocap/scripts/verify_localization_skill.py) -- more accurate than the single-pixel-centroid approach it replaced, which had a systematic few-cm bias toward the visible near-surface point.
"""

# kind=code level=3 status=stable dependencies=['localize_object_point_cloud']

class LocalizeObject3D:
    """Locate an object in 3D world/robot-base coordinates by natural-
    language description, using the same mask -> point cloud -> outlier
    filtering -> oriented-bounding-box idea cap-x's own get_object_pose /
    sample_grasp_pose use (reimplemented directly here, no cap-x code
    dependency)."""

    def __init__(self, localize_object_point_cloud):
        self.localize_object_point_cloud = localize_object_point_cloud

    def __call__(self, text_prompt: str, camera_name: str | None = None):
        """Pipeline: segment + back-project the object's full mask to a
        point cloud (localize_object_point_cloud), remove statistical
        outliers (noisy/edge pixels near the mask boundary or spilling onto
        neighboring geometry), then take the oriented bounding box's center
        as the object's 3D position -- much more robust than a single
        pixel's depth reading, which is why the naive "segment one pixel,
        read its depth" approach this replaced had a systematic few-cm bias
        toward the visible near-surface point.

        Note: uses privileged (simulator ground-truth) depth for correct
        metric scale. ``estimate_depth`` (Depth Anything 3) only predicts
        *relative* monocular depth and is not a drop-in metric-scale
        substitute here without external calibration -- swap it in only for
        tasks that need relative ordering/comparison, not absolute targeting.

        Args:
            text_prompt: what to look for, e.g. "red cube".
            camera_name: which camera to use (defaults to the env's main view).

        Returns:
            length-3 array (x, y, z) in meters, or None if not found.
        """
        import numpy as np

        points = self.localize_object_point_cloud(text_prompt, camera_name)
        if len(points) == 0:
            return None
        if len(points) < 4:
            return np.mean(points, axis=0)

        try:
            import open3d as o3d

            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(points)
            filtered, _ = pcd.remove_statistical_outlier(nb_neighbors=min(20, len(points) - 1), std_ratio=2.0)
            if len(filtered.points) < 4:
                return np.mean(points, axis=0)
            obb = filtered.get_oriented_bounding_box()
            return np.asarray(obb.center, dtype=np.float64)
        except Exception:
            # open3d unavailable, or a degenerate (near-planar/collinear)
            # point set that get_oriented_bounding_box() can't handle:
            # fall back to a robust (median, outlier-resistant) centroid
            # rather than failing outright.
            return np.median(points, axis=0)


SKILL_CLASS = LocalizeObject3D
