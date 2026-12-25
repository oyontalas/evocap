import pytest

from benchmark.presets import register_preset_skills
from evocap.core.types import SkillStatus
from evocap.skills.library import SkillLibrary

_L1_CLIENT_SKILL_NAMES = {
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
_L2_NAMES = {"segment_pixel_center", "localize_object_point_cloud"}
_L3_NAMES = {"localize_object_3d"}


def test_disabled_tools_hide_their_dependents_without_deleting_skills(tmp_path):
    library = SkillLibrary(tmp_path / "skills")
    register_preset_skills(library)
    tools = {"goto_pose": lambda: None}
    library.set_atomic_tool_names(set(tools))
    assert {record.name for record in library.usable_skills()} == {"goto_pose"}
    assert library.inject_into_namespace({}, atomic_tools=tools) == ["goto_pose"]
    assert "LocalizeObject3D" not in library.get_skill_docs()
    library.set_atomic_tool_names(_L1_CLIENT_SKILL_NAMES)
    assert "LocalizeObject3D" in library.get_skill_docs()


def test_register_preset_skills_hierarchy(tmp_path):
    library = SkillLibrary(tmp_path / "skills")
    register_preset_skills(library, platform="robosuite")

    expected_names = _L1_CLIENT_SKILL_NAMES | _L2_NAMES | _L3_NAMES
    assert set(library.records) == expected_names

    # L1: one client skill per atomic perception/camera/control tool.
    for name in _L1_CLIENT_SKILL_NAMES:
        assert library.get(name).level == 1

    for name in _L2_NAMES:
        assert library.get(name).level == 2

    localize_skill = library.get("localize_object_3d")
    point_cloud_skill = library.get("localize_object_point_cloud")
    assert localize_skill.level == 3
    assert localize_skill.level > point_cloud_skill.level

    for record in library.records.values():
        assert record.predefined is True
        assert record.status == SkillStatus.STABLE
        assert record.platform == "robosuite"
        assert record.class_name  # every skill is a real class


def test_preset_skills_are_protected_from_mutation(tmp_path):
    library = SkillLibrary(tmp_path / "skills")
    register_preset_skills(library)

    with pytest.raises(ValueError):
        library.remove("localize_object_3d")
    with pytest.raises(ValueError):
        library.deprecate("segment_pixel_center")

    from evocap.core.types import SkillDoc, SkillRecord

    overwrite = SkillRecord(
        name="localize_object_3d",
        code="class LocalizeObject3D:\n    def __init__(self):\n        pass\n\n    def __call__(self):\n        return None\n",
        doc=SkillDoc(purpose="x", usage="x", tests="x"),
        predefined=False,
    )
    with pytest.raises(ValueError):
        library.upsert(overwrite)


def test_register_preset_skills_is_idempotent(tmp_path):
    library = SkillLibrary(tmp_path / "skills")
    register_preset_skills(library)
    register_preset_skills(library)
    assert len(library.records) == len(_L1_CLIENT_SKILL_NAMES | _L2_NAMES | _L3_NAMES)


def test_preset_skill_code_is_injectable_and_composable():
    """The skill code must actually parse/exec and, once instantiated with
    its constructor-injected dependencies, call through to whatever atomic
    tools happen to be bound in the namespace -- this doesn't hit real
    services, it just checks the composition wiring with fakes."""
    import numpy as np

    library = SkillLibrary.__new__(SkillLibrary)  # avoid touching disk
    from benchmark.presets import (
        client_skill_code,
        _LOCALIZE_OBJECT_3D_CODE,
        _LOCALIZE_OBJECT_POINT_CLOUD_CODE,
        _SEGMENT_PIXEL_CENTER_CODE,
    )

    fake_mask = np.ones((2, 2), dtype=bool)
    namespace: dict = {
        "capture_camera_image": lambda camera_name=None: np.zeros((4, 4, 3)),
        "segment_object": lambda image, text_prompt: {
            "pixel_center": (1.0, 2.0),
            "mask": fake_mask,
            "score": 0.9,
        },
        "capture_camera_depth": lambda camera_name=None: np.ones((4, 4)),
        "pixel_to_world_point": lambda pixel_xy, depth_map, camera_name=None: np.array([1.0, 2.0, 3.0]),
        "mask_to_world_points": lambda mask, depth_map, camera_name=None: np.array(
            [[1.0, 2.0, 3.0], [1.01, 2.01, 3.0], [0.99, 1.99, 3.0], [1.0, 2.02, 2.99]]
        ),
    }

    def _instantiate(code: str, class_name: str, name: str):
        ns: dict = {}
        exec(code, ns, ns)  # noqa: S102
        cls = ns[class_name]
        import inspect

        params = [p for p in inspect.signature(cls.__init__).parameters if p != "self"]
        instance = cls(**{p: namespace[p] for p in params})
        namespace[name] = instance
        return instance

    _instantiate(client_skill_code("segment_object", "SegmentObject", "wrap"), "SegmentObject", "segment_object")
    _instantiate(
        client_skill_code("capture_camera_image", "CaptureCameraImage", "wrap"),
        "CaptureCameraImage",
        "capture_camera_image",
    )
    _instantiate(
        client_skill_code("capture_camera_depth", "CaptureCameraDepth", "wrap"),
        "CaptureCameraDepth",
        "capture_camera_depth",
    )
    _instantiate(
        client_skill_code("pixel_to_world_point", "PixelToWorldPoint", "wrap"),
        "PixelToWorldPoint",
        "pixel_to_world_point",
    )
    _instantiate(
        client_skill_code("mask_to_world_points", "MaskToWorldPoints", "wrap"),
        "MaskToWorldPoints",
        "mask_to_world_points",
    )
    _instantiate(_SEGMENT_PIXEL_CENTER_CODE, "SegmentPixelCenter", "segment_pixel_center")
    _instantiate(_LOCALIZE_OBJECT_POINT_CLOUD_CODE, "LocalizeObjectPointCloud", "localize_object_point_cloud")
    _instantiate(_LOCALIZE_OBJECT_3D_CODE, "LocalizeObject3D", "localize_object_3d")

    assert namespace["segment_pixel_center"]("red cube") == (1.0, 2.0)
    cloud = namespace["localize_object_point_cloud"]("red cube")
    assert cloud.shape == (4, 3)
    result = namespace["localize_object_3d"]("red cube")
    assert result is not None
    assert np.allclose(result, [1.0, 2.0, 3.0], atol=0.05)
