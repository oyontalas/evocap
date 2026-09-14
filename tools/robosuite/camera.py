"""Camera atomic tools for Robosuite/MuJoCo envs, backing the preset
multi-level localization skill (see ``benchmark.presets``).

These bind to one specific, already-rendering-enabled env instance (same
pattern as ``tools.robosuite.privileged.build_privileged_tool_registry``
-- called once per episode, after ``env.reset()``), unlike the perception
tools in ``tools.perception_services`` which are stateless HTTP
clients. Requires the env to have been constructed with
``enable_render=True`` (see ``benchmark.tasks``) -- these tools raise a
clear error rather than silently returning garbage if the offscreen
renderer wasn't set up.
"""

from __future__ import annotations

import numpy as np
import viser.transforms as vtf
from robosuite.utils.camera_utils import (
    get_camera_extrinsic_matrix,
    get_camera_intrinsic_matrix,
    get_camera_transform_matrix,
    get_real_depth_map,
    transform_from_pixels_to_world,
)

from envs.base import BaseEnv
from tools.base import ToolRegistry


def _require_render(env: BaseEnv) -> None:
    if not getattr(env, "render_camera_names", None):
        raise RuntimeError(
            "Camera tools need the env constructed with enable_render=True "
            "(no cameras configured -- render_camera_names is empty)."
        )


def build_camera_tool_registry(env: BaseEnv, *, examples: tuple[str, ...] = ()) -> ToolRegistry:
    """Construct camera atomic tools bound to one episode's env instance.

    Merge with :func:`tools.robosuite.privileged.build_privileged_tool_registry`
    and :func:`tools.perception_services.build_perception_tool_registry` via
    :meth:`~tools.base.ToolRegistry.merge` to get the full atomic
    surface the preset localization skill (:mod:`benchmark.presets`)
    needs.
    """
    _require_render(env)
    default_camera = env.save_camera_name
    sim = env.robosuite_env.sim
    height, width = env._render_height, env._render_width

    def capture_camera_image(camera_name: str | None = None) -> np.ndarray:
        """Render the current frame from a camera as an RGB image.

        Args:
            camera_name: which camera to render (defaults to the env's main
                third-person view if omitted).

        Returns:
            HxWx3 uint8 RGB array.

        Example:
            >>> image = capture_camera_image()
        """
        name = camera_name or default_camera
        rgb = sim.render(camera_name=name, width=width, height=height, depth=False)
        return rgb[::-1].copy()  # MuJoCo renders upside-down relative to image convention

    def capture_camera_depth(camera_name: str | None = None) -> np.ndarray:
        """Render the current frame's ground-truth metric depth map.

        Note: this reads privileged simulator depth (exact, in meters) --
        it is the reference/verification counterpart to
        ``estimate_depth`` (Depth Anything 3), which only predicts
        *relative* monocular depth and cannot recover absolute scale on
        its own.

        Args:
            camera_name: which camera to render (defaults to the env's main
                third-person view if omitted).

        Returns:
            HxW float32 array, depth in meters.

        Example:
            >>> depth = capture_camera_depth()
        """
        name = camera_name or default_camera
        _, depth_buf = sim.render(camera_name=name, width=width, height=height, depth=True)
        depth_buf = depth_buf[::-1]
        real_depth = get_real_depth_map(sim, depth_buf)
        return np.asarray(real_depth).astype(np.float32).reshape(height, width)

    def get_camera_params(camera_name: str | None = None) -> dict[str, np.ndarray]:
        """Read a camera's intrinsics and world-frame pose.

        Args:
            camera_name: which camera (defaults to the env's main
                third-person view if omitted).

        Returns:
            dict with keys ``intrinsics`` (3x3 K matrix), ``extrinsics``
            (4x4 camera-to-world pose, MuJoCo world frame), and
            ``pixel_to_world`` (4x4 matrix suitable for back-projecting a
            pixel + depth to MuJoCo world coordinates -- see
            ``pixel_to_world_point``, which converts the result to the
            robot-base frame every other atomic tool/skill here uses).

        Example:
            >>> params = get_camera_params()
            >>> K = params["intrinsics"]
        """
        name = camera_name or default_camera
        extrinsics = get_camera_extrinsic_matrix(sim=sim, camera_name=name)
        intrinsics = get_camera_intrinsic_matrix(sim=sim, camera_name=name, camera_height=height, camera_width=width)
        world_to_pixel = get_camera_transform_matrix(sim=sim, camera_name=name, camera_height=height, camera_width=width)
        pixel_to_world = np.linalg.inv(world_to_pixel)
        return {"intrinsics": intrinsics, "extrinsics": extrinsics, "pixel_to_world": pixel_to_world}

    def pixel_to_world_point(pixel_xy: tuple[float, float], depth_map: np.ndarray, camera_name: str | None = None) -> np.ndarray:
        """Back-project one pixel (given its depth map) to a 3D point in the
        robot base frame -- the same frame ``get_object_pose``/``goto_pose``
        and every other privileged control tool here use, so the result is
        directly usable as a target for ``goto_pose`` with no further
        conversion.

        Args:
            pixel_xy: (x, y) pixel coordinates (x=column, y=row).
            depth_map: HxW depth map covering the same camera view (e.g.
                from ``capture_camera_depth`` or a metric-scale estimate).
            camera_name: which camera the pixel/depth came from.

        Returns:
            length-3 array, the (x, y, z) robot-base-frame position in meters.

        Example:
            >>> depth = capture_camera_depth()
            >>> point = pixel_to_world_point((120.0, 84.0), depth)
        """
        params = get_camera_params(camera_name)
        # robosuite's transform_from_pixels_to_world (and project_points_from_world_to_camera,
        # its inverse) expect pixels as (row, col) = (y, x) -- NOT (x, y) -- despite "pixel_xy"
        # naming being the natural convention for callers (e.g. segment_object's pixel_center).
        px, py = pixel_xy
        pixels = np.array([[py, px]], dtype=np.float64)
        depth_batched = depth_map[None, ..., None]  # [1, H, W, 1], per transform_from_pixels_to_world's contract
        world_pts = transform_from_pixels_to_world(pixels, depth_batched, params["pixel_to_world"])
        point_world = np.asarray(world_pts[0], dtype=np.float64)
        base_to_world = vtf.SE3(wxyz_xyz=env.base_link_wxyz_xyz)
        return base_to_world.inverse().apply(point_world)

    def mask_to_world_points(mask: np.ndarray, depth_map: np.ndarray, camera_name: str | None = None) -> np.ndarray:
        """Back-project every pixel under a segmentation mask to a 3D point
        cloud in the robot base frame, using the corresponding depth map.

        This is the same "mask -> per-pixel depth -> point cloud" step
        cap-x's own ``get_object_pose``/``sample_grasp_pose`` use (before
        statistical outlier removal + an oriented bounding box) -- borrowed
        as an idea and reimplemented here directly against
        ``robosuite.utils.camera_utils``, with no dependency on any cap-x
        code/class. Exact per-pixel indexing (not bilinear sampling), since
        mask pixel coordinates are already exact integers.

        Args:
            mask: HxW boolean array, e.g. ``segment_object(...)["mask"]``.
            depth_map: HxW depth map covering the same camera view, e.g.
                from ``capture_camera_depth``.
            camera_name: which camera the mask/depth came from.

        Returns:
            (N, 3) array of robot-base-frame points, one per ``True`` pixel
            in ``mask`` (``N == 0`` if the mask is empty or None).

        Example:
            >>> mask = segment_object(image, "red cube")["mask"]
            >>> depth = capture_camera_depth()
            >>> points = mask_to_world_points(mask, depth)
        """
        if mask is None:
            return np.zeros((0, 3), dtype=np.float64)
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            return np.zeros((0, 3), dtype=np.float64)
        params = get_camera_params(camera_name)
        z = depth_map[ys, xs].astype(np.float64)
        # Same pixel convention transform_from_pixels_to_world uses internally:
        # cam_pts = [x_col * z, y_row * z, z, 1] (see pixel_to_world_point above).
        ones = np.ones_like(z)
        cam_pts = np.stack([xs.astype(np.float64) * z, ys.astype(np.float64) * z, z, ones], axis=-1)  # (N, 4)
        world_pts = (params["pixel_to_world"] @ cam_pts.T).T[:, :3]  # (N, 3)
        base_to_world = vtf.SE3(wxyz_xyz=env.base_link_wxyz_xyz)
        return base_to_world.inverse().apply(world_pts)

    registry = ToolRegistry()
    registry.register(capture_camera_image, examples=examples)
    registry.register(capture_camera_depth)
    registry.register(get_camera_params)
    registry.register(pixel_to_world_point)
    registry.register(mask_to_world_points)
    return registry


__all__ = ["build_camera_tool_registry"]
