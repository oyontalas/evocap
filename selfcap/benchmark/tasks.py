"""SelfCAP benchmark: task-goal registry (no difficulty tiers).

CaP-X's benchmark (``CaP-Bench``) organizes each task into many *tiers*:
privileged / high-level-visual / reduced / exampleless / skill-library /
multi-turn / hillclimb-ensemble variants, each a separate YAML config. Per
this project's brief, we don't need that tier axis -- only "what task needs
to be completed" is kept, so we can still compare apples-to-apples with
cap-x's task suite while running our own (much simpler) self-improving
executor/summarizer loop against it.

Each entry mirrors one cap-x task family, carrying just enough information
to run it (or note that it isn't runnable in this project's lean setup) and
to compare against cap-x's published task goals:

- ``goal``: the natural-language task goal (copied from the corresponding
  cap-x ``PROMPT``, trimmed of tier-specific API-usage instructions).
- ``low_level_env``: the ``selfcap.envs`` low-level env registry key.
- ``api``: the control API name this project actually exercises (we only
  wire up the privileged, ground-truth-state APIs; see README for why).
- ``runnable``: whether this project's lean dependency set can run it today
  (robosuite tasks: yes; LIBERO/BEHAVIOR/real-robot: needs extra deps that
  aren't part of the lean install).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class BenchmarkTask:
    name: str
    family: str  # "robosuite" | "libero" | "behavior" | "real"
    goal: str
    low_level_env: str
    api: str
    runnable: bool = True
    notes: str = ""


TASKS: dict[str, BenchmarkTask] = {}


def _register(task: BenchmarkTask) -> None:
    TASKS[task.name] = task


# ---------------------------------------------------------------------------
# Robosuite / Franka (runnable with this project's lean dependency set)
# ---------------------------------------------------------------------------
_register(BenchmarkTask(
    name="cube_lift",
    family="robosuite",
    goal="Pick up the red cube and lift it.",
    low_level_env="franka_robosuite_cube_lift_low_level",
    api="FrankaControlPrivilegedApi",
))
_register(BenchmarkTask(
    name="cube_stack",
    family="robosuite",
    goal=(
        "Pick up the red cube and gently stack it on top of the green cube, "
        "then release it."
    ),
    low_level_env="franka_robosuite_cubes_low_level",
    api="FrankaControlPrivilegedApi",
))
_register(BenchmarkTask(
    name="cube_restack",
    family="robosuite",
    goal="Restack the cubes so that the red cube ends up on top of the green cube.",
    low_level_env="franka_robosuite_cubes_restack_low_level",
    api="FrankaControlPrivilegedApi",
    runnable=True,
    notes="Third task in the basic experiment alongside cube_lift/cube_stack.",
))
_register(BenchmarkTask(
    name="spill_wipe",
    family="robosuite",
    goal="Wipe up the brown spill on the table.",
    low_level_env="franka_robosuite_spill_wipe_low_level",
    api="FrankaControlSpillWipePrivilegedApi",
    runnable=False,
    notes="Privileged spill-wipe API needs the PyRoKi/JAX stack in cap-x; not ported to local IK.",
))
_register(BenchmarkTask(
    name="nut_assembly",
    family="robosuite",
    goal="Insert the brown square nut onto the brown square peg.",
    low_level_env="franka_robosuite_nut_assembly_low_level",
    api="FrankaControlNutAssemblyPrivilegedApi",
    runnable=False,
    notes="Not exercised in the basic experiment; API is registered and copied directly from cap-x.",
))
_register(BenchmarkTask(
    name="two_arm_lift",
    family="robosuite",
    goal="Both arms cooperatively lift the pot by its two handles.",
    low_level_env="two_arm_lift_robosuite",
    api="FrankaTwoArmLiftPrivilegedApi",
    runnable=False,
    notes="Bimanual privileged API also depends on cap-x's remote PyRoKi IK; local IK only covers single-arm.",
))
_register(BenchmarkTask(
    name="two_arm_handover",
    family="robosuite",
    goal="Arm 0 picks up the hammer and hands it to Arm 1.",
    low_level_env="two_arm_handover_robosuite",
    api="FrankaHandoverPrivilegedApi",
    runnable=False,
    notes="Same bimanual IK limitation as two_arm_lift.",
))

# ---------------------------------------------------------------------------
# LIBERO (needs the LIBERO-PRO third_party checkout + its own deps)
# ---------------------------------------------------------------------------
_register(BenchmarkTask(
    name="libero_language_goal",
    family="libero",
    goal="Follow a LIBERO-suite natural-language instruction (spatial/goal/object suites).",
    low_level_env="franka_libero_low_level",
    api="FrankaLiberoPrivilegedApi",
    runnable=False,
    notes="Needs LIBERO-PRO + its bundled assets/deps; not installed in this project's lean venv.",
))

# ---------------------------------------------------------------------------
# BEHAVIOR-1K / R1Pro (needs OmniGibson + b1k assets)
# ---------------------------------------------------------------------------
_register(BenchmarkTask(
    name="r1pro_pickup_radio",
    family="behavior",
    goal="Pick up the radio in the BEHAVIOR-1K scene.",
    low_level_env="r1pro_b1k_low_level",
    api="R1ProControlApi",
    runnable=False,
    notes="Needs OmniGibson/BEHAVIOR-1K assets + torch-based perception; not installed here.",
))
_register(BenchmarkTask(
    name="r1pro_pickup_trash",
    family="behavior",
    goal="Pick up the trash / soda can in the BEHAVIOR-1K scene.",
    low_level_env="r1pro_b1k_low_level",
    api="R1ProControlApi",
    runnable=False,
    notes="Same BEHAVIOR-1K dependency as r1pro_pickup_radio.",
))

# ---------------------------------------------------------------------------
# Real robot
# ---------------------------------------------------------------------------
_register(BenchmarkTask(
    name="real_franka_pick_place",
    family="real",
    goal="Pick up the red cube and stack it on the green cube (real Franka).",
    low_level_env="franka_real_low_level",
    api="FrankaControlApi",
    runnable=False,
    notes="Requires physical hardware; out of scope for any simulated comparison.",
))


def list_tasks(*, runnable_only: bool = False, family: str | None = None) -> list[BenchmarkTask]:
    tasks = list(TASKS.values())
    if runnable_only:
        tasks = [t for t in tasks if t.runnable]
    if family is not None:
        tasks = [t for t in tasks if t.family == family]
    return tasks


def get_task(name: str) -> BenchmarkTask:
    return TASKS[name]


__all__ = ["BenchmarkTask", "TASKS", "list_tasks", "get_task"]
