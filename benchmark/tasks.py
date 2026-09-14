"""Task registry for the EvoCAP validation benchmark.

Four robosuite/Franka tasks, increasing in required composition depth:

  - ``cube_lift``     1 cube,  0 sub-goals   (sanity check)
  - ``cube_stack``    2 cubes, 1 sub-goal    (pick a cube, place on another)
  - ``cube_restack``  2 cubes, 2 sub-goals   (move one aside, then stack)
  - ``cube_tower``    3 cubes, 2 chained sub-goals, in a specific ORDER
                      (the new, harder task -- see
                      ``envs.simulators.robosuite_cubes_tower`` for
                      why this specifically stresses skill composition/reuse)

Each :class:`~evocap.core.types.TaskSpec` only stores an env *factory* (not
an instance) since every trial gets a fresh env instance -- robosuite envs
are not safely re-entrant across concurrent/sequential unrelated trials
sharing one ``FrankaControlPrivilegedApi`` (the API binds to one env at
construction).

These four are variations of *one* task category (Franka cube manipulation
on Robosuite), not four unrelated tasks, so they intentionally share a
single ``skill_group`` (``_CUBE_MANIPULATION_SKILL_GROUP`` below) and
therefore one skill library (``evocap/skills/robosuite/cube_manipulation/``)
rather than four isolated ones. This is what makes cross-task skill reuse
and the ``VERIFIED -> STABLE`` promotion rule (reused across >= 2 *distinct*
tasks, see ``Evolver``) actually mean something in practice: a
``pick_and_lift`` skill distilled from a ``cube_lift`` trial becomes
immediately available to a ``cube_stack``/``cube_tower`` trial in the same
round, not just a same-named duplicate independently re-learned per task.

A second platform, LIBERO (``libero_*`` tasks below), lives in the same
registry alongside Robosuite. The two platforms are *mutually exclusive at
the venv level* -- LIBERO needs a different, older robosuite fork than the
one Robosuite's own cube tasks use (see ``envs/simulators/__init__.py``'s
"NOTE: Can only have one of Robosuite or LIBERO installed at a time!"), so
each ``_xxx_env`` factory below does its simulator import *inside* the
function body rather than at module top -- this file must stay importable
(and every *other* platform's tasks still listable via ``list_tasks()``)
regardless of which one venv you're actually running in; only calling a
given platform's factory requires that platform's venv.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from evocap.core.types import TaskSpec

if TYPE_CHECKING:
    from envs.base import BaseEnv

# ``enable_render`` switches the underlying env to also build an offscreen
# renderer (cameras) -- needed for ``env.enable_video_capture()`` to have
# any frames to capture. Off by default since it's meaningfully slower per
# step than the privileged, camera-less fast path used for the bulk of
# training/eval trials.


def _cube_lift_env(seed: int, max_steps: int, *, enable_render: bool = False) -> "BaseEnv":
    from envs.simulators.robosuite_cube_lift import FrankaRobosuiteCubeLiftLowLevel

    return FrankaRobosuiteCubeLiftLowLevel(seed=seed, privileged=True, enable_render=enable_render, max_steps=max_steps)


def _cube_stack_env(seed: int, max_steps: int, *, enable_render: bool = False) -> "BaseEnv":
    from envs.simulators.robosuite_cubes import FrankaRobosuiteCubesLowLevel

    return FrankaRobosuiteCubesLowLevel(seed=seed, privileged=True, enable_render=enable_render, max_steps=max_steps)


def _cube_restack_env(seed: int, max_steps: int, *, enable_render: bool = False) -> "BaseEnv":
    from envs.simulators.robosuite_cubes_restack import FrankaRobosuiteCubesRestackLowLevel

    return FrankaRobosuiteCubesRestackLowLevel(
        seed=seed, privileged=True, enable_render=enable_render, max_steps=max_steps
    )


def _cube_tower_env(seed: int, max_steps: int, *, enable_render: bool = False) -> "BaseEnv":
    from envs.simulators.robosuite_cubes_tower import FrankaRobosuiteCubesTowerLowLevel

    return FrankaRobosuiteCubesTowerLowLevel(
        seed=seed, privileged=True, enable_render=enable_render, max_steps=max_steps
    )


def _libero_env(suite_name: str, task_id: int):
    """Return an ``env_factory`` closure for one (suite, task_id) LIBERO-PRO
    task -- ``functools.partial`` isn't used here specifically so the
    ``envs.simulators.libero`` import stays deferred to call time (see
    module docstring)."""

    def factory(seed: int, max_steps: int, *, enable_render: bool = False) -> "BaseEnv":
        from envs.simulators.libero import FrankaLiberoTask

        # LIBERO's own offscreen renderer is always on (``OffScreenRenderEnv``);
        # ``enable_render`` only gates *this project's* video-capture/camera-tool
        # wiring, unlike Robosuite where it also toggles the renderer itself.
        del enable_render
        return FrankaLiberoTask(suite_name=suite_name, task_id=task_id, privileged=True, max_steps=max_steps, seed=seed)

    return factory


# One shared skill_group for the whole cube-manipulation task category --
# see the module docstring for why.
_CUBE_MANIPULATION_SKILL_GROUP = "cube_manipulation"

# Same idea for the LIBERO-PRO tasks below: one shared skill_group across
# every LIBERO tabletop pick-place task, easy (single, unambiguous target
# object) to hard (target disambiguated only by its spatial relation to
# other objects, requiring the Executor to actually reason/compute over
# ``get_all_object_poses()`` rather than call ``get_object_pose`` with the
# task's own wording).
_LIBERO_TABLETOP_SKILL_GROUP = "tabletop_pick_place"

# LIBERO tasks intentionally left with an empty ``fallback_task_prompt`` (see
# ``TaskSpec.fallback_task_prompt``'s use in
# ``SelfImprovementLoop.run_trial``: ``task.fallback_task_prompt or
# info.get("task_prompt")``) so the actual LLM-facing prompt is always
# LIBERO's own BDDL-derived language instruction returned via
# ``FrankaLiberoEnv.reset()``'s ``info["task_prompt"]``, not a hardcoded
# duplicate of it that could drift from the real per-(suite, task_id) text.

_REGISTRY: dict[str, TaskSpec] = {
    "cube_lift": TaskSpec(
        name="cube_lift",
        env_factory=_cube_lift_env,
        fallback_task_prompt=(
            "Pick up the red cube and lift it at least 15cm above the table. Quaternions are WXYZ."
        ),
        max_steps=800,
        difficulty=0,
        platform="robosuite",
        skill_group=_CUBE_MANIPULATION_SKILL_GROUP,
    ),
    "cube_stack": TaskSpec(
        name="cube_stack",
        env_factory=_cube_stack_env,
        fallback_task_prompt=(
            "Pick up the red cube and stack it on top of the green cube. Quaternions are WXYZ."
        ),
        max_steps=1500,
        difficulty=1,
        platform="robosuite",
        skill_group=_CUBE_MANIPULATION_SKILL_GROUP,
    ),
    "cube_restack": TaskSpec(
        name="cube_restack",
        env_factory=_cube_restack_env,
        fallback_task_prompt=(
            "The green cube starts stacked on top of the red cube. Move the green cube aside, "
            "then place the red cube on top of the green cube (i.e. swap their stacking order). "
            "Quaternions are WXYZ."
        ),
        max_steps=1500,
        difficulty=2,
        platform="robosuite",
        skill_group=_CUBE_MANIPULATION_SKILL_GROUP,
    ),
    "cube_tower": TaskSpec(
        name="cube_tower",
        env_factory=_cube_tower_env,
        fallback_task_prompt=(
            "Build a 3-cube tower in this exact bottom-to-top color order: blue cube, then red "
            "cube, then green cube. All three cubes start separated on the table. Quaternions "
            "are WXYZ."
        ),
        max_steps=2000,
        difficulty=2,
        platform="robosuite",
        skill_group=_CUBE_MANIPULATION_SKILL_GROUP,
    ),
    "libero_object_0": TaskSpec(
        name="libero_object_0",
        env_factory=_libero_env("libero_object", 0),
        fallback_task_prompt="",
        max_steps=4000,
        difficulty=0,
        platform="libero",
        skill_group=_LIBERO_TABLETOP_SKILL_GROUP,
    ),
    "libero_object_1": TaskSpec(
        name="libero_object_1",
        env_factory=_libero_env("libero_object", 1),
        fallback_task_prompt="",
        max_steps=4000,
        difficulty=0,
        platform="libero",
        skill_group=_LIBERO_TABLETOP_SKILL_GROUP,
    ),
    "libero_spatial_0": TaskSpec(
        name="libero_spatial_0",
        env_factory=_libero_env("libero_spatial", 0),
        fallback_task_prompt="",
        max_steps=4000,
        difficulty=1,
        platform="libero",
        skill_group=_LIBERO_TABLETOP_SKILL_GROUP,
    ),
}


def get_task(name: str) -> TaskSpec:
    if name not in _REGISTRY:
        raise KeyError(f"Unknown task '{name}'. Available: {sorted(_REGISTRY)}")
    return _REGISTRY[name]


def list_tasks() -> list[str]:
    return sorted(_REGISTRY)


__all__ = ["get_task", "list_tasks"]
