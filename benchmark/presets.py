"""Hand-authored, predefined skills for the Robosuite validation benchmark.

Unlike everything else in :mod:`evocap.skills`, these are *not* proposed by
the Evolver from a trajectory -- they're installed directly via
:func:`register_preset_skills` (see
``evocap/scripts/install_preset_skills.py``) with ``predefined=True``, which
makes :class:`~evocap.skills.library.SkillLibrary` refuse any later attempt
to modify/deprecate/remove them.

Three layers:

  - **L1 client skills, one per atomic tool** -- covers *every* atomic tool
    a task's episode has available, not just perception: the privileged
    control primitives (``get_object_pose``, ``sample_grasp_pose``,
    ``goto_pose``, ``open_gripper``, ``close_gripper``) exactly as much as
    the perception/camera tools (``segment_object``, ``estimate_depth``,
    ``caption_image``, ``caption_video``, ``capture_camera_image``,
    ``capture_camera_depth``, ``get_camera_params``, ``pixel_to_world_point``,
    ``mask_to_world_points``). Each one's ``__init__`` takes exactly the
    identically-named atomic tool as its sole constructor dependency and
    just forwards ``__call__`` to it -- a skill is, at minimum, a tool
    wrapped in the skill format, so every atomic tool is *also*
    browsable/composable through the skill library, not just the bare
    ``ToolRegistry``.

    That constructor dependency is never something the Executor LLM has to
    supply, though: because the parameter name is identical to a real atomic
    tool's name, :meth:`~evocap.skills.library.SkillLibrary.inject_into_namespace`
    auto-fills it (see ``_wrap_init_with_tool_defaults``), so generated code
    just writes ``skill = GetObjectPose()``. This is deliberate platform-
    agnosticism: the LLM only ever sees/writes skill *classes*, never a raw,
    platform-specific tool name -- it's simply invisible plumbing.
  - **L2 point-cloud extraction** -- ``localize_object_point_cloud`` (mask ->
    per-pixel depth -> point cloud in the robot base frame). Every one of
    its dependencies also happens to be an atomic tool, so it too is
    auto-wired and zero-argument-constructible.
  - **L3 composite** -- ``localize_object_3d`` reimplements cap-x's original
    SAM+depth+camera back-projection localization *idea* -- full-mask point
    cloud, statistical outlier removal, oriented-bounding-box center -- not
    its code/class hierarchy, on top of the L1/L2 skills. Its one dependency
    (``localize_object_point_cloud``) is a *skill*, not an atomic tool, so
    this is the one layer here where the LLM must genuinely construct and
    pass an instance itself -- true skill-to-skill composition, not
    auto-wired plumbing:

        L0 (atomic tools, ``tools``): segment_object,
            capture_camera_image, capture_camera_depth, get_camera_params,
            pixel_to_world_point, mask_to_world_points, estimate_depth,
            caption_image, caption_video, get_object_pose, sample_grasp_pose,
            goto_pose, open_gripper, close_gripper
        L1 (client skills, this module): one per L0 tool above
        L2: segment_pixel_center          (segment_object + capture_camera_image)
        L2: localize_object_point_cloud   (segment_object + capture_camera_image
                                            + capture_camera_depth + mask_to_world_points)
        L3: localize_object_3d            (localize_object_point_cloud, then
                                            open3d outlier removal + OBB center)
"""

from __future__ import annotations

from evocap.core.types import SkillDoc, SkillRecord, SkillStatus
from evocap.skills.library import SkillLibrary

_ATOMIC_TOOL_NAMES = {
    # perception / camera
    "segment_object",
    "estimate_depth",
    "caption_image",
    "caption_video",
    "capture_camera_image",
    "capture_camera_depth",
    "get_camera_params",
    "pixel_to_world_point",
    "mask_to_world_points",
    # privileged control
    "get_object_pose",
    "sample_grasp_pose",
    "goto_pose",
    "open_gripper",
    "close_gripper",
}

# ---------------------------------------------------------------------------
# L1: one thin client skill per atomic perception/camera tool.
# ---------------------------------------------------------------------------

_CLIENT_SKILLS: dict[str, tuple[str, str, str]] = {
    # tool_name: (ClassName, one-line purpose, usage)
    #
    # Usage strings deliberately show zero-argument construction
    # (``skill = ClassName()``), not ``ClassName(tool_name=<atomic tool>)``:
    # each class's sole constructor parameter is named identically to the
    # atomic tool it wraps, so ``SkillLibrary.inject_into_namespace`` auto-
    # fills it for you (see ``_wrap_init_with_tool_defaults`` in
    # ``evocap/evocap/skills/library.py``) -- the Executor LLM never needs
    # to know the underlying tool's name exists at all.
    "segment_object": (
        "SegmentObject",
        "Locate an object in an RGB image by natural-language description (SAM3 client skill).",
        'skill = SegmentObject(); skill(image, "red cube")',
    ),
    "estimate_depth": (
        "EstimateDepth",
        "Estimate a per-pixel relative monocular depth map for an RGB image (Depth Anything 3 client skill).",
        "skill = EstimateDepth(); skill(image)",
    ),
    "caption_image": (
        "CaptionImage",
        "Ask a vision-language model to describe/answer a question about an RGB image (Qwen3.5-2B client skill).",
        'skill = CaptionImage(); skill(image, "What color is the cube?")',
    ),
    "caption_video": (
        "CaptionVideo",
        "Ask a vision-language model to describe/answer a question about a short RGB frame sequence.",
        'skill = CaptionVideo(); skill(frames, "What happened?")',
    ),
    "capture_camera_image": (
        "CaptureCameraImage",
        "Render the current frame from a simulator camera as an RGB image.",
        "skill = CaptureCameraImage(); skill()",
    ),
    "capture_camera_depth": (
        "CaptureCameraDepth",
        "Render the current frame's ground-truth metric depth map from a simulator camera.",
        "skill = CaptureCameraDepth(); skill()",
    ),
    "get_camera_params": (
        "GetCameraParams",
        "Read a simulator camera's intrinsics and world-frame pose.",
        "skill = GetCameraParams(); skill()",
    ),
    "pixel_to_world_point": (
        "PixelToWorldPoint",
        "Back-project one pixel (given its depth map) to a 3D point in the robot base frame.",
        "skill = PixelToWorldPoint(); skill((120.0, 84.0), depth_map)",
    ),
    "mask_to_world_points": (
        "MaskToWorldPoints",
        "Back-project every pixel under a segmentation mask (given its depth map) to a 3D point cloud in the robot base frame.",
        "skill = MaskToWorldPoints(); skill(mask, depth_map)",
    ),
    "get_object_pose": (
        "GetObjectPose",
        "Get an object's pose (position, orientation, extent) from a natural-language description, using privileged ground-truth simulator state.",
        'skill = GetObjectPose(); pos, quat, extent = skill("red cube", return_bbox_extent=True)',
    ),
    "sample_grasp_pose": (
        "SampleGraspPose",
        "Sample a grasp position/orientation for an object from a natural-language description.",
        'skill = SampleGraspPose(); pos, quat = skill("red cube")',
    ),
    "goto_pose": (
        "GotoPose",
        "Move to an XYZ target in metres using the grasp quaternion. Positive X extends "
        "the arm away from its base. To clear space temporarily, prefer a short lateral "
        "move along Y towards the centre of the workspace. Avoid long forward reaches. "
        "A positive z_approach performs both the approach and descent in one call.",
        "skill = GotoPose(); skill(pos, quat, z_approach=0.1)",
    ),
    "open_gripper": (
        "OpenGripper",
        "Open the gripper fully.",
        "skill = OpenGripper(); skill()",
    ),
    "close_gripper": (
        "CloseGripper",
        "Close the gripper fully (grasp).",
        "skill = CloseGripper(); skill()",
    ),
}


def client_skill_code(tool_name: str, class_name: str, purpose: str) -> str:
    """Generate one L1 client-skill class's source (thin ``__call__`` pass-
    through to a single, identically-named atomic tool dependency).

    Public (no leading underscore) since ``benchmark.presets_libero`` reuses
    this exact code-gen for LIBERO's own atomic tools rather than
    duplicating it -- the *pattern* (name-matched constructor dependency ->
    auto-wired zero-arg construction) is platform-agnostic even though the
    concrete tool sets differ.
    """
    return f'''\
class {class_name}:
    """{purpose}"""

    def __init__(self, {tool_name}):
        self.{tool_name} = {tool_name}

    def __call__(self, *args, **kwargs):
        return self.{tool_name}(*args, **kwargs)
'''


# ---------------------------------------------------------------------------
# L2/L3: composite localization skills.
# ---------------------------------------------------------------------------

_SEGMENT_PIXEL_CENTER_CODE = '''\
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
'''

_LOCALIZE_OBJECT_POINT_CLOUD_CODE = '''\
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
'''

_LOCALIZE_OBJECT_3D_CODE = '''\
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
'''


def register_preset_skills(library: SkillLibrary, *, platform: str = "robosuite") -> None:
    """Install every predefined skill: one L1 client skill per atomic tool
    (perception, camera, *and* privileged control) plus the L2/L3
    mask-based 3D localization skill hierarchy.

    Idempotent: re-running this against a library that already has these
    skills just re-upserts identical, still-``predefined`` records.
    """
    library.set_atomic_tool_names(_ATOMIC_TOOL_NAMES | {r.name for r in library.records.values() if r.level == 0})

    for tool_name, (class_name, purpose, usage) in _CLIENT_SKILLS.items():
        library.upsert(
            SkillRecord(
                name=tool_name,
                code=client_skill_code(tool_name, class_name, purpose),
                doc=SkillDoc(
                    purpose=purpose,
                    usage=usage,
                    tests=(
                        "Thin pass-through wrapper: correctness is exactly the underlying atomic tool's "
                        "correctness, verified separately (see evocap/README.md's 'Perception services' "
                        "section for each service's own verification)."
                    ),
                    examples=(
                        f">>> skill = {class_name}()  # the underlying tool is auto-wired in for you\n"
                        f">>> skill(...)  # same args/return as the wrapped tool",
                    ),
                ),
                status=SkillStatus.STABLE,
                source_tasks=("preset",),
                platform=platform,
                predefined=True,
            )
        )

    library.upsert(
        SkillRecord(
            name="segment_pixel_center",
            code=_SEGMENT_PIXEL_CENTER_CODE,
            doc=SkillDoc(
                purpose="Find an object's 2D pixel location in the current camera view by natural-language description.",
                usage=(
                    "skill = SegmentPixelCenter()  # both dependencies are atomic tools, auto-wired in; "
                    "skill(text_prompt, camera_name=None) -> (x, y) | None"
                ),
                tests=(
                    "Verified against the real SAM3 segmentation service on synthetic scenes with a single "
                    "colored object on a plain background: returns a pixel center within the object's mask "
                    "when present, and None when the prompt describes nothing in view."
                ),
                examples=(
                    '>>> skill = SegmentPixelCenter()\n'
                    '>>> skill("red cube")\n(128.4, 96.1)',
                    '>>> skill("nonexistent object")\nNone',
                ),
            ),
            status=SkillStatus.STABLE,
            source_tasks=("preset",),
            platform=platform,
            predefined=True,
        )
    )
    library.upsert(
        SkillRecord(
            name="localize_object_point_cloud",
            code=_LOCALIZE_OBJECT_POINT_CLOUD_CODE,
            doc=SkillDoc(
                purpose="Segment an object by natural-language description and back-project its full mask to a 3D point cloud in the robot base frame.",
                usage=(
                    "skill = LocalizeObjectPointCloud()  # all 4 dependencies are atomic tools, auto-wired in; "
                    "skill(text_prompt, camera_name=None) -> np.ndarray[N, 3]"
                ),
                tests=(
                    "Verified against the real SAM3 segmentation service + Robosuite ground-truth depth: "
                    "every masked pixel back-projects to a point near the object's true surface; empty "
                    "(N == 0) when the prompt describes nothing in view."
                ),
                examples=(
                    '>>> skill = LocalizeObjectPointCloud()\n'
                    '>>> skill("red cube").shape\n(842, 3)  # one row per masked pixel',
                    '>>> skill("nonexistent object").shape\n(0, 3)',
                ),
            ),
            status=SkillStatus.STABLE,
            source_tasks=("preset",),
            platform=platform,
            predefined=True,
        )
    )
    library.upsert(
        SkillRecord(
            name="localize_object_3d",
            code=_LOCALIZE_OBJECT_3D_CODE,
            doc=SkillDoc(
                purpose="Find an object's 3D world/robot-base position by natural-language description, for use as a grasp/approach target.",
                usage=(
                    "skill = LocalizeObject3D(localize_object_point_cloud=LocalizeObjectPointCloud()); "
                    "skill(text_prompt, camera_name=None) -> np.ndarray[3] | None"
                ),
                tests=(
                    "Verified end-to-end against the real SAM3 + Robosuite ground-truth-depth stack: the "
                    "returned 3D point (oriented-bounding-box center of the outlier-filtered point cloud) "
                    "matches the simulator's known object position within a few centimeters across repeated "
                    "seeds (see evocap/scripts/verify_localization_skill.py) -- more accurate than the "
                    "single-pixel-centroid approach it replaced, which had a systematic few-cm bias toward "
                    "the visible near-surface point."
                ),
                examples=(
                    '>>> point_cloud_skill = LocalizeObjectPointCloud()\n'
                    '>>> skill = LocalizeObject3D(localize_object_point_cloud=point_cloud_skill)\n'
                    '>>> skill("red cube")\narray([0.56, 0.02, -0.05])  # approx, object center (OBB), not near-surface point',
                    '>>> skill("purple ball")  # not in the scene\nNone',
                ),
            ),
            status=SkillStatus.STABLE,
            source_tasks=("preset",),
            platform=platform,
            predefined=True,
        )
    )


def install_for_tasks(loop, tasks) -> None:
    """Initialize each distinct run-local library once, before any trial."""
    from benchmark.presets_libero import register_libero_preset_skills

    registrars = {"libero": register_libero_preset_skills, "robosuite": register_preset_skills}
    if loop.skill_root_base is None:
        raise ValueError("Preset runs need an isolated skill directory")
    loop.skill_root_base.mkdir(parents=True, exist_ok=False)
    for task in tasks:
        library = loop.skills_for(task)
        if not library.records:
            registrars[task.platform](library, platform=task.platform)
            library.save()


__all__ = ["register_preset_skills", "install_for_tasks"]
