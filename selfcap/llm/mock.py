"""A deterministic-but-imperfect mock LLM for offline experimentation.

This sandbox has no reachable LLM API by default, so this project needs a
way to exercise the *entire* executor -> environment -> summarizer ->
experience loop without a real model. ``MockLLM`` plays that role: given a
task and (optionally) accumulated skills/experience/error-feedback, it
returns Python code using simple, seeded template logic.

It is intentionally *not* perfectly reliable: with some probability it
introduces small, realistic mistakes (skipping ``z_approach``, using the
wrong object name, forgetting to open the gripper first, ...). This gives
the ``SummarizerAgent`` genuine failures to debug and genuine successes to
distill into skills/principles, so the self-improvement loop has something
real to do -- exactly the property we want for a basic experiment, even
though the "model" itself is a stub.

Swap in a real model at any time by setting ``model`` to anything other
than ``"mock"`` on the executor/summarizer config and providing
``SELFCAP_API_KEY`` (or the relevant provider's key) -- see README.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any


@dataclass
class MockContext:
    """Structured info the mock uses instead of parsing free-text prompts."""

    task_name: str
    primary_object: str = "red cube"
    secondary_object: str | None = None  # e.g. "green cube" for stacking
    goal_kind: str = "lift"  # "lift" | "stack" | "restack"
    error_feedback: str | None = None  # stderr from a previous failed attempt
    hint_text: str = ""  # retrieved skill/experience text, used to bias behavior
    attempt: int = 0
    seed: int = 0


_LIFT_TEMPLATE_GOOD = '''
import numpy as np

grasp_pos, grasp_quat = sample_grasp_pose("{primary}")
open_gripper()
goto_pose(grasp_pos, grasp_quat, z_approach=0.1)
close_gripper()
lift_pos = grasp_pos + np.array([0.0, 0.0, 0.15])
goto_pose(lift_pos, grasp_quat)
'''.strip()

_LIFT_TEMPLATE_BUGGY_NO_APPROACH = '''
import numpy as np

grasp_pos, grasp_quat = sample_grasp_pose("{primary}")
open_gripper()
goto_pose(grasp_pos, grasp_quat)
close_gripper()
lift_pos = grasp_pos + np.array([0.0, 0.0, 0.15])
goto_pose(lift_pos, grasp_quat)
'''.strip()

_LIFT_TEMPLATE_BUGGY_NO_OPEN = '''
import numpy as np

grasp_pos, grasp_quat = sample_grasp_pose("{primary}")
goto_pose(grasp_pos, grasp_quat, z_approach=0.1)
close_gripper()
lift_pos = grasp_pos + np.array([0.0, 0.0, 0.15])
goto_pose(lift_pos, grasp_quat)
'''.strip()

_LIFT_TEMPLATE_BUGGY_TYPO = '''
import numpy as np

grasp_pos, grasp_quat = sample_grasp_pose("{primary}")
open_gripper()
goto_pose(grasp_pos, grasp_quat, z_approach=0.1)
close_gripper()
lift_pos = grasp_position + np.array([0.0, 0.0, 0.15])
goto_pose(lift_pos, grasp_quat)
'''.strip()

_STACK_TEMPLATE_GOOD = '''
import numpy as np

_, _, primary_ext = get_object_pose("{primary}", return_bbox_extent=True)
_, _, secondary_ext = get_object_pose("{secondary}", return_bbox_extent=True)

pick_pos, pick_quat = sample_grasp_pose("{primary}")
open_gripper()
goto_pose(pick_pos, pick_quat, z_approach=0.1)
close_gripper()

lifted_pos = pick_pos + np.array([0.0, 0.0, 0.2])
goto_pose(lifted_pos, pick_quat)

secondary_pos, _, _ = get_object_pose("{secondary}", return_bbox_extent=False)
place_pos = secondary_pos.copy()
place_pos[2] = secondary_pos[2] + secondary_ext[2] / 2 + primary_ext[2] / 2

goto_pose(place_pos, pick_quat, z_approach=0.1)
open_gripper()

retract_pos = place_pos + np.array([0.0, 0.0, 0.1])
goto_pose(retract_pos, pick_quat)
'''.strip()

# Releases the cube immediately after grasping instead of lifting/placing
# it on the secondary cube first -- the cube is dropped right back where
# it was picked up, so the stack can't complete.
_STACK_TEMPLATE_BUGGY_EARLY_RELEASE = '''
import numpy as np

_, _, primary_ext = get_object_pose("{primary}", return_bbox_extent=True)
_, _, secondary_ext = get_object_pose("{secondary}", return_bbox_extent=True)

pick_pos, pick_quat = sample_grasp_pose("{primary}")
open_gripper()
goto_pose(pick_pos, pick_quat, z_approach=0.1)
close_gripper()
open_gripper()
'''.strip()

_STACK_TEMPLATE_BUGGY_TYPO = '''
import numpy as np

_, _, primary_ext = get_object_pose("{primary}", return_bbox_extent=True)
_, _, secondary_ext = get_object_pose("{secondary}", return_bbox_extent=True)

pick_pos, pick_quat = sample_grasp_pose("{primary}")
open_gripper()
goto_pose(pick_pos, pick_quat, z_approach=0.1)
close_gripper()

lifted_pos = pick_position + np.array([0.0, 0.0, 0.2])
goto_pose(lifted_pos, pick_quat)

secondary_pos, _, _ = get_object_pose("{secondary}", return_bbox_extent=False)
place_pos = secondary_pos.copy()
place_pos[2] = secondary_pos[2] + secondary_ext[2] / 2 + primary_ext[2] / 2

goto_pose(place_pos, pick_quat, z_approach=0.1)
open_gripper()
'''.strip()

# ``primary`` = the cube that starts on the *bottom* and must end up on
# *top* (e.g. "red cube"); ``secondary`` = the cube that starts on top and
# must be moved aside first, then becomes the new base (e.g. "green cube").
# Mirrors ``envs/tasks/franka/franka_cube_restack.py``'s ORACLE_CODE.
_RESTACK_TEMPLATE_GOOD = '''
import numpy as np

_, _, top_ext = get_object_pose("{secondary}", return_bbox_extent=True)
_, _, bottom_ext = get_object_pose("{primary}", return_bbox_extent=True)

top_pos, top_quat = sample_grasp_pose("{secondary}")
open_gripper()
goto_pose(top_pos, top_quat, z_approach=0.1)
close_gripper()
aside_pos = top_pos + np.array([-0.15, 0.0, 0.1])
goto_pose(aside_pos, top_quat)
open_gripper()

pick_pos, pick_quat = sample_grasp_pose("{primary}")
open_gripper()
goto_pose(pick_pos, pick_quat, z_approach=0.1)
close_gripper()
lifted_pos = pick_pos + np.array([0.0, 0.0, 0.2])
goto_pose(lifted_pos, pick_quat)

base_pos, _, _ = get_object_pose("{secondary}", return_bbox_extent=False)
place_pos = base_pos.copy()
place_pos[2] = base_pos[2] + top_ext[2] / 2 + bottom_ext[2] / 2

goto_pose(place_pos, pick_quat, z_approach=0.1)
open_gripper()

retract_pos = place_pos + np.array([0.0, 0.0, 0.1])
goto_pose(retract_pos, pick_quat)
'''.strip()

# Releases the top cube immediately after grasping it instead of moving it
# aside -- it's dropped right back in its original stacked position, so the
# bottom cube it's still sitting on can never be freed/grasped and the
# restack can't complete.
_RESTACK_TEMPLATE_BUGGY_EARLY_RELEASE = '''
import numpy as np

_, _, top_ext = get_object_pose("{secondary}", return_bbox_extent=True)
_, _, bottom_ext = get_object_pose("{primary}", return_bbox_extent=True)

top_pos, top_quat = sample_grasp_pose("{secondary}")
open_gripper()
goto_pose(top_pos, top_quat, z_approach=0.1)
close_gripper()
open_gripper()
'''.strip()

_RESTACK_TEMPLATE_BUGGY_TYPO = '''
import numpy as np

_, _, top_ext = get_object_pose("{secondary}", return_bbox_extent=True)
_, _, bottom_ext = get_object_pose("{primary}", return_bbox_extent=True)

top_pos, top_quat = sample_grasp_pose("{secondary}")
open_gripper()
goto_pose(top_pos, top_quat, z_approach=0.1)
close_gripper()
aside_pos = top_position + np.array([-0.15, 0.0, 0.1])
goto_pose(aside_pos, top_quat)
open_gripper()

pick_pos, pick_quat = sample_grasp_pose("{primary}")
open_gripper()
goto_pose(pick_pos, pick_quat, z_approach=0.1)
close_gripper()
lifted_pos = pick_pos + np.array([0.0, 0.0, 0.2])
goto_pose(lifted_pos, pick_quat)

base_pos, _, _ = get_object_pose("{secondary}", return_bbox_extent=False)
place_pos = base_pos.copy()
place_pos[2] = base_pos[2] + top_ext[2] / 2 + bottom_ext[2] / 2

goto_pose(place_pos, pick_quat, z_approach=0.1)
open_gripper()
'''.strip()


def _select_template(ctx: MockContext) -> str:
    """Choose a template, biased toward correctness as ``hint_text`` grows.

    This is the mechanism through which retrieved skills/experience actually
    make the mock "better" over iterations: the more accumulated guidance
    text there is, the lower the chance of picking a buggy template. It's a
    deliberately simple stand-in for what a real LLM would do when given
    better in-context examples/principles.
    """
    rng = random.Random((ctx.seed, ctx.task_name, ctx.attempt, len(ctx.hint_text)))

    # Fixing a previous error takes priority: mock "reads" the stderr and
    # avoids the class of bug that most plausibly caused it.
    _GOOD_BY_GOAL_KIND = {
        "lift": _LIFT_TEMPLATE_GOOD,
        "stack": _STACK_TEMPLATE_GOOD,
        "restack": _RESTACK_TEMPLATE_GOOD,
    }
    if ctx.error_feedback:
        # Mock "reads" the stderr and just falls back to the known-good
        # template for this goal kind (see debug_fix's docstring).
        return _GOOD_BY_GOAL_KIND.get(ctx.goal_kind, _LIFT_TEMPLATE_GOOD)

    # Base error rate decreases as more guidance text has accumulated,
    # capturing (in a toy way) that retrieved skills/principles help.
    base_p_bug = 0.55
    reduction = min(0.5, 0.05 * ctx.hint_text.count("\n"))
    p_bug = max(0.05, base_p_bug - reduction)

    if rng.random() > p_bug:
        return _GOOD_BY_GOAL_KIND.get(ctx.goal_kind, _LIFT_TEMPLATE_GOOD)

    if ctx.goal_kind == "lift":
        return rng.choice([
            _LIFT_TEMPLATE_BUGGY_NO_APPROACH,
            _LIFT_TEMPLATE_BUGGY_NO_OPEN,
            _LIFT_TEMPLATE_BUGGY_TYPO,
        ])
    if ctx.goal_kind == "restack":
        return rng.choice([
            _RESTACK_TEMPLATE_BUGGY_EARLY_RELEASE,
            _RESTACK_TEMPLATE_BUGGY_TYPO,
        ])
    return rng.choice([
        _STACK_TEMPLATE_BUGGY_EARLY_RELEASE,
        _STACK_TEMPLATE_BUGGY_TYPO,
    ])


class MockLLM:
    """Drop-in stand-in for a real model, used when ``model == "mock"``."""

    def generate_code(self, ctx: MockContext) -> dict[str, Any]:
        template = _select_template(ctx)
        code = template.format(primary=ctx.primary_object, secondary=ctx.secondary_object or "")
        reasoning = (
            f"[mock] task={ctx.task_name} attempt={ctx.attempt} "
            f"guidance_chars={len(ctx.hint_text)} error_feedback={'yes' if ctx.error_feedback else 'no'}"
        )
        return {"content": f"```python\n{code}\n```", "reasoning": reasoning}

    def debug_fix(self, ctx: MockContext, failing_code: str) -> dict[str, Any]:
        """Propose a fix for ``failing_code`` given ``ctx.error_feedback``.

        The mock "fix" is simply: fall back to the known-good template for
        this task, i.e. simulate a competent debugger converging on a
        correct solution after seeing the error -- which is exactly the
        behavior we want to validate in the orchestrator's debug loop.
        """
        good_template = {
            "lift": _LIFT_TEMPLATE_GOOD,
            "stack": _STACK_TEMPLATE_GOOD,
            "restack": _RESTACK_TEMPLATE_GOOD,
        }.get(ctx.goal_kind, _LIFT_TEMPLATE_GOOD)
        code = good_template.format(primary=ctx.primary_object, secondary=ctx.secondary_object or "")
        reasoning = f"[mock-debug] task={ctx.task_name} fixing after error: {(ctx.error_feedback or '')[:120]}"
        return {"content": f"```python\n{code}\n```", "reasoning": reasoning}

    def abstract_skill(self, task_name: str, code: str) -> dict[str, Any]:
        """Propose a generalized, reusable skill function from ``code``.

        Real-LLM version would ask the model to name/parameterize a
        repeated pattern; the mock recognizes the two templates it itself
        produces and abstracts them into named helpers, which is enough to
        exercise the skill-library promotion path end-to-end.
        """
        if "lift_pos = grasp_pos" in code:
            skill = '''
def pick_and_lift(object_name: str, lift_height: float = 0.15):
    """Grasp ``object_name`` and lift it straight up by ``lift_height`` meters.

    Args:
        object_name: Natural-language description of the object to pick up.
        lift_height: How far to lift after grasping, in meters.
    """
    grasp_pos, grasp_quat = sample_grasp_pose(object_name)
    open_gripper()
    goto_pose(grasp_pos, grasp_quat, z_approach=0.1)
    close_gripper()
    lift_pos = grasp_pos + np.array([0.0, 0.0, lift_height])
    goto_pose(lift_pos, grasp_quat)
    return lift_pos, grasp_quat
'''.strip()
            name = "pick_and_lift"
        elif "aside_pos" in code:
            skill = '''
def restack(bottom_object_name: str, top_object_name: str):
    """Restack two cubes so ``bottom_object_name`` ends up on top of
    ``top_object_name`` (which currently sits on top of ``bottom_object_name``).

    Args:
        bottom_object_name: The cube currently on the bottom, to end up on top.
        top_object_name: The cube currently on top, moved aside then used as the new base.
    """
    _, _, top_ext = get_object_pose(top_object_name, return_bbox_extent=True)
    _, _, bottom_ext = get_object_pose(bottom_object_name, return_bbox_extent=True)

    top_pos, top_quat = sample_grasp_pose(top_object_name)
    open_gripper()
    goto_pose(top_pos, top_quat, z_approach=0.1)
    close_gripper()
    aside_pos = top_pos + np.array([-0.15, 0.0, 0.1])
    goto_pose(aside_pos, top_quat)
    open_gripper()

    pick_pos, pick_quat = sample_grasp_pose(bottom_object_name)
    open_gripper()
    goto_pose(pick_pos, pick_quat, z_approach=0.1)
    close_gripper()
    lifted_pos = pick_pos + np.array([0.0, 0.0, 0.2])
    goto_pose(lifted_pos, pick_quat)

    base_pos, _, _ = get_object_pose(top_object_name, return_bbox_extent=False)
    place_pos = base_pos.copy()
    place_pos[2] = base_pos[2] + top_ext[2] / 2 + bottom_ext[2] / 2

    goto_pose(place_pos, pick_quat, z_approach=0.1)
    open_gripper()

    retract_pos = place_pos + np.array([0.0, 0.0, 0.1])
    goto_pose(retract_pos, pick_quat)
'''.strip()
            name = "restack"
        else:
            skill = '''
def stack_on_top(object_name: str, target_object_name: str):
    """Pick up ``object_name`` and stack it on top of ``target_object_name``.

    Args:
        object_name: The object to pick up and place.
        target_object_name: The object to place ``object_name`` on top of.
    """
    _, _, obj_ext = get_object_pose(object_name, return_bbox_extent=True)
    _, _, target_ext = get_object_pose(target_object_name, return_bbox_extent=True)

    pick_pos, pick_quat = sample_grasp_pose(object_name)
    open_gripper()
    goto_pose(pick_pos, pick_quat, z_approach=0.1)
    close_gripper()

    lifted_pos = pick_pos + np.array([0.0, 0.0, 0.2])
    goto_pose(lifted_pos, pick_quat)

    target_pos, _, _ = get_object_pose(target_object_name, return_bbox_extent=False)
    place_pos = target_pos.copy()
    place_pos[2] = target_pos[2] + target_ext[2] / 2 + obj_ext[2] / 2

    goto_pose(place_pos, pick_quat, z_approach=0.1)
    open_gripper()

    retract_pos = place_pos + np.array([0.0, 0.0, 0.1])
    goto_pose(retract_pos, pick_quat)
'''.strip()
            name = "stack_on_top"
        return {"name": name, "code": skill}


__all__ = ["MockLLM", "MockContext"]
