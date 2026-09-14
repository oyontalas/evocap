"""Cube-manipulation-specific canned fixtures for :class:`evocap.llm.mock.MockLLMClient`.

Kept out of ``evocap.llm.mock`` itself so the core offline mock stays
task/platform-agnostic -- see that module's docstring. Everything here is
injected into a ``MockLLMClient`` via constructor arguments; nothing here is
imported by core EvoCAP code.
"""

from __future__ import annotations

import re

from evocap.llm.mock import BugMode, MockLLMClient

_LIFT_TEMPLATE = """\
pick_pos, pick_quat = sample_grasp_pose("red cube")
goto_pose(pick_pos, pick_quat, z_approach=0.1)
close_gripper()
lift_pos = pick_pos.copy()
lift_pos[2] += 0.20
goto_pose(lift_pos, pick_quat)
"""

_STACK_TEMPLATE = """\
import numpy as np
_, _, base_ext = get_object_pose("green cube", return_bbox_extent=True)
_, _, top_ext = get_object_pose("red cube", return_bbox_extent=True)
pick_pos, pick_quat = sample_grasp_pose("red cube")
goto_pose(pick_pos, pick_quat, z_approach=0.1)
close_gripper()
lift_pos = pick_pos.copy()
lift_pos[2] += 0.15
goto_pose(lift_pos, pick_quat)
base_pos, _, _ = get_object_pose("green cube")
place_pos = base_pos.copy()
place_pos[2] = base_pos[2] + base_ext[2] + top_ext[2]
place_quat = np.array([0.0, 0.0, 1.0, 0.0])
goto_pose(place_pos, place_quat, z_approach=0.1)
open_gripper()
"""

_RESTACK_TEMPLATE = """\
import numpy as np


def _stack(top_name, base_name):
    _, _, base_ext = get_object_pose(base_name, return_bbox_extent=True)
    _, _, top_ext = get_object_pose(top_name, return_bbox_extent=True)
    pick_pos, pick_quat = sample_grasp_pose(top_name)
    goto_pose(pick_pos, pick_quat, z_approach=0.12)
    close_gripper()
    lift_pos = pick_pos.copy()
    lift_pos[2] += 0.18
    goto_pose(lift_pos, pick_quat)
    base_pos, _, _ = get_object_pose(base_name)
    place_pos = base_pos.copy()
    place_pos[2] = base_pos[2] + base_ext[2] + top_ext[2]
    place_quat = np.array([0.0, 0.0, 1.0, 0.0])
    goto_pose(place_pos, place_quat, z_approach=0.12)
    open_gripper()


def _move_aside(name, x_offset):
    pos, quat = sample_grasp_pose(name)
    goto_pose(pos, quat, z_approach=0.12)
    close_gripper()
    lift_pos = pos.copy()
    lift_pos[2] += 0.18
    goto_pose(lift_pos, quat)
    target = lift_pos.copy()
    target[0] += x_offset
    goto_pose(target, quat)
    target[2] = pos[2]
    goto_pose(target, quat, z_approach=0.05)
    open_gripper()


_move_aside("green cube", 0.15)
_stack("red cube", "green cube")
"""

_TOWER_TEMPLATE = """\
import numpy as np


def _stack(top_name, base_name):
    _, _, base_ext = get_object_pose(base_name, return_bbox_extent=True)
    _, _, top_ext = get_object_pose(top_name, return_bbox_extent=True)
    pick_pos, pick_quat = sample_grasp_pose(top_name)
    goto_pose(pick_pos, pick_quat, z_approach=0.12)
    close_gripper()
    lift_pos = pick_pos.copy()
    lift_pos[2] += 0.18
    goto_pose(lift_pos, pick_quat)
    base_pos, _, _ = get_object_pose(base_name)
    place_pos = base_pos.copy()
    place_pos[2] = base_pos[2] + base_ext[2] + top_ext[2]
    place_quat = np.array([0.0, 0.0, 1.0, 0.0])
    goto_pose(place_pos, place_quat, z_approach=0.12)
    open_gripper()


_stack("red cube", "blue cube")
_stack("green cube", "red cube")
"""

CUBE_CLEAN_TEMPLATES: dict[str, str] = {
    "cube_lift": _LIFT_TEMPLATE,
    "cube_stack": _STACK_TEMPLATE,
    "cube_restack": _RESTACK_TEMPLATE,
    "cube_tower": _TOWER_TEMPLATE,
}


def _drop_first(pattern: str) -> BugMode:
    regex = re.compile(pattern)

    def transform(code: str) -> str:
        return regex.sub("", code, count=1)

    return transform


def _replace_first(pattern: str, repl: str) -> BugMode:
    regex = re.compile(pattern)

    def transform(code: str) -> str:
        return regex.sub(repl, code, count=1)

    return transform


# Generic, task-agnostic corruptions applied to whichever clean template was
# selected -- simulates the kind of small logic bug a first codegen attempt
# plausibly makes, giving ``debug_fix`` something real to fix.
CUBE_BUG_MODES: list[tuple[str, BugMode]] = [
    ("skip_close_gripper", _drop_first(r"\n[ \t]*close_gripper\(\)\n")),
    ("skip_open_gripper", _drop_first(r"\n[ \t]*open_gripper\(\)\n")),
    ("no_z_approach", _drop_first(r", z_approach=[0-9.]+")),
    ("wrong_lift_axis", _replace_first(r"lift_pos\[2\] \+=", "lift_pos[0] +=")),
]

_STACK_ON_SKILL_CODE = '''\
class StackOn:
    """Grasp one cube and place it on top of another, computing placement
    height from each cube's bounding-box extent rather than a fixed offset."""

    def __init__(self, get_object_pose, sample_grasp_pose, goto_pose, close_gripper, open_gripper):
        self.get_object_pose = get_object_pose
        self.sample_grasp_pose = sample_grasp_pose
        self.goto_pose = goto_pose
        self.close_gripper = close_gripper
        self.open_gripper = open_gripper

    def __call__(self, top_name, base_name):
        import numpy as np

        _, _, base_ext = self.get_object_pose(base_name, return_bbox_extent=True)
        _, _, top_ext = self.get_object_pose(top_name, return_bbox_extent=True)
        pick_pos, pick_quat = self.sample_grasp_pose(top_name)
        self.goto_pose(pick_pos, pick_quat, z_approach=0.1)
        self.close_gripper()
        lift_pos = pick_pos.copy()
        lift_pos[2] += 0.15
        self.goto_pose(lift_pos, pick_quat)
        base_pos, _, _ = self.get_object_pose(base_name)
        place_pos = base_pos.copy()
        place_pos[2] = base_pos[2] + base_ext[2] + top_ext[2]
        place_quat = np.array([0.0, 0.0, 1.0, 0.0])
        self.goto_pose(place_pos, place_quat, z_approach=0.1)
        self.open_gripper()
'''

# Only ``cube_stack``'s clean template has no top-level function of its own
# for ``MockLLMClient._propose_skill`` to re-wrap (unlike the restack/tower
# templates' inline ``_stack``), so it needs an explicit canned proposal --
# named "StackOn" to match the class name the mock derives from ``_stack``,
# so a later restack/tower trial's proposal collides (same name) and
# exercises the Evolver's MODIFY path in mock-LLM smoke runs.
CUBE_CANNED_SKILL_PROPOSALS: dict[str, str] = {
    "cube_stack": _STACK_ON_SKILL_CODE,
}


def build_mock_llm_client() -> MockLLMClient:
    """The one place ``scripts/run_training.py``/``scripts/run_ablation.py``
    build a fully-fixtured offline mock LLM for the cube-manipulation
    benchmark."""
    return MockLLMClient(
        clean_templates=CUBE_CLEAN_TEMPLATES,
        bug_modes=CUBE_BUG_MODES,
        canned_skill_proposals=CUBE_CANNED_SKILL_PROPOSALS,
    )


__all__ = [
    "CUBE_CLEAN_TEMPLATES",
    "CUBE_BUG_MODES",
    "CUBE_CANNED_SKILL_PROPOSALS",
    "build_mock_llm_client",
]
