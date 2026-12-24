"""Hand-authored, predefined skills for the LIBERO-PRO validation benchmark
(``libero_*`` tasks in ``benchmark.tasks``).

Same idea and installation mechanism as ``benchmark.presets`` (the Robosuite
preset skills): installed via :func:`register_libero_preset_skills` with
``predefined=True`` (Evolver may never modify/deprecate/remove these), one
L1 client skill per privileged atomic tool
(``tools.libero.privileged.build_libero_privileged_tool_registry``), each
constructor taking exactly the identically-named atomic tool as its sole
dependency so :meth:`~evocap.skills.library.SkillLibrary.inject_into_namespace`
auto-fills it and the Executor writes ``skill = GetObjectPose()`` with zero
arguments -- see ``benchmark.presets``'s module docstring for the full
rationale (identical here, just against LIBERO's tool set instead of
Robosuite's).

No L2/L3 composite localization skill here yet: LIBERO privileged control
doesn't need one (``get_object_pose``/``sample_grasp_pose`` already read
ground-truth object state directly, same as Robosuite's), and no LIBERO
camera/perception atomic tools are wired up yet (see
``benchmark.tool_registry.build_libero_tool_registry``'s docstring) for a
mask-based localization skill to be built on top of.

``get_all_object_poses`` has no Robosuite equivalent (Robosuite's cube
tasks only ever need 1-2 named cubes, always addressable directly by
color), but matters a lot more for LIBERO: several tasks describe their
target only by its spatial relation to other objects (e.g. "the black bowl
between the plate and the ramekin" -- ``libero_spatial_0``), which the
Executor can only resolve by pulling every object's pose and comparing
distances/positions in code, not by guessing a single natural-language
query string to hand to ``get_object_pose``.
"""

from __future__ import annotations

from benchmark.presets import client_skill_code
from evocap.core.types import SkillDoc, SkillRecord, SkillStatus
from evocap.skills.library import SkillLibrary

_ATOMIC_TOOL_NAMES = {
    "get_object_pose",
    "get_all_object_poses",
    "sample_grasp_pose",
    "goto_pose",
    "open_gripper",
    "close_gripper",
}

_CLIENT_SKILLS: dict[str, tuple[str, str, str]] = {
    # tool_name: (ClassName, one-line purpose, usage)
    "get_object_pose": (
        "GetObjectPose",
        "Get one object's pose (position, orientation) from a natural-language/scene-object-name description, using privileged ground-truth simulator state.",
        'skill = GetObjectPose(); pos, quat_wxyz = skill("alphabet_soup")',
    ),
    "get_all_object_poses": (
        "GetAllObjectPoses",
        "Get every object's position in metres and WXYZ orientation in the robot frame. "
        "Use the returned names verbatim, including any instance suffixes. Multiple objects "
        "can have the same type. For a spatial description compare all candidates in XY "
        "relative to the named landmarks. Name order and instance numbers do not encode location.",
        "skill = GetAllObjectPoses(); poses = skill()  # {name: (pos, quat_wxyz)}",
    ),
    "sample_grasp_pose": (
        "SampleGraspPose",
        "Return the object's centre and a downward gripper quaternion. This is a starting "
        "pose, with no collision or width check. For wide hollow objects, pinch one wall "
        "with one finger inside and the other outside. Check object height after lifting.",
        'skill = SampleGraspPose(); pos, quat = skill("alphabet_soup")',
    ),
    "goto_pose": (
        "GotoPose",
        "Move the end-effector to a target pose via inverse kinematics, optionally approaching from directly above first.",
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


def register_libero_preset_skills(library: SkillLibrary, *, platform: str = "libero") -> None:
    """Install one L1 client skill per LIBERO privileged atomic tool.

    Idempotent -- safe to re-run any time this module's ``_CLIENT_SKILLS``
    changes; it just re-upserts the (still ``predefined=True``) records.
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
                        "Thin pass-through wrapper: correctness is exactly the underlying privileged "
                        "atomic tool's correctness (ground-truth simulator state, no perception in the loop)."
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


__all__ = ["register_libero_preset_skills"]
