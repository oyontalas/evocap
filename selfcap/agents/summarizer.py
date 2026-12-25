"""SummarizerAgent: improves erroring code and distills reusable skills/experience.

Per the project brief, this agent has two responsibilities, kept as two
methods:

  1. ``debug_fix`` -- given code that failed (with its stderr), propose a
     corrected version. This is the "对于出错的代码进行改进" (improve code
     that errored) responsibility.
  2. ``abstract_skill`` -- given code from a *successful* trial, and the
     project's evolving ``SkillLibrary``, decide whether this trial
     re-implements something worth promoting into a named, reusable,
     documented function other tasks/agents can call directly. This is the
     "对于重复实现的功能实现凝练抽象成可以被其他agent调用的技能"
     (abstract repeatedly-implemented functionality into a callable skill)
     responsibility.

It additionally implements the EvolveR-inspired experience distillation step
(``distill_experience``): summarizing a trajectory (success or failure) into
a short natural-language principle stored in the
``selfcap.experience.ExperienceManager`` for retrieval on future tasks. This
generalizes cap-x's skill library (which only stores *code*) with EvolveR's
notion of storing *why something worked/failed* as retrievable guidance --
useful even when no clean, reusable code skill can be extracted.
"""

from __future__ import annotations

from dataclasses import dataclass

from selfcap.agents.base import DEBUG_SYSTEM_PROMPT, AgentModelConfig, build_codegen_prompt
from selfcap.experience.manager import ExperienceManager
from selfcap.experience.prompts import DISTILL_CAUTIONARY_PROMPT, DISTILL_GUIDING_PROMPT
from selfcap.llm import router as llm_router
from selfcap.llm.client import query_model
from selfcap.llm.mock import MockContext
from selfcap.skills.library import SkillLibrary
from selfcap.utils.launch_utils import _extract_code

# A skill is promoted to the shared library once it has recurred at least
# this many times, mirroring cap-x's SkillLibrary.get_promoted_skills default.
DEFAULT_MIN_OCCURRENCES = 2


@dataclass
class DebugResult:
    code: str
    raw_response: str
    reasoning: str | None


@dataclass
class AbstractionResult:
    proposed: bool
    skill_name: str | None = None
    promoted: bool = False


class SummarizerAgent:
    def __init__(self, model_config: AgentModelConfig | None = None) -> None:
        self.model_config = model_config or AgentModelConfig()

    # ------------------------------------------------------------------
    # (1) Debug/improve erroring code
    # ------------------------------------------------------------------
    def debug_fix(
        self,
        *,
        task_name: str,
        task_prompt: str,
        api_docs: str,
        failing_code: str,
        error_feedback: str,
        skill_docs: str = "",
        experience_text: str = "",
        mock_context: MockContext | None = None,
    ) -> DebugResult:
        prompt = build_codegen_prompt(
            system_prompt=DEBUG_SYSTEM_PROMPT,
            task_prompt=task_prompt,
            api_docs=api_docs,
            skill_docs=skill_docs,
            experience_text=experience_text,
            error_feedback=error_feedback,
            previous_code=failing_code,
        )
        args = self.model_config.to_model_query_args()
        if mock_context is not None:
            mock_context.error_feedback = error_feedback
        out = llm_router.debug_fix(args, prompt, failing_code=failing_code, mock_ctx=mock_context)
        code = _extract_code(out["content"])[0]
        return DebugResult(code=code, raw_response=out["content"], reasoning=out.get("reasoning"))

    # ------------------------------------------------------------------
    # (2) Abstract repeated implementations into callable skills
    # ------------------------------------------------------------------
    def abstract_skill(
        self,
        *,
        task_name: str,
        code: str,
        skill_library: SkillLibrary,
        min_occurrences: int = DEFAULT_MIN_OCCURRENCES,
    ) -> AbstractionResult:
        """Extract functions from ``code`` and promote recurring ones.

        Two layers, matching cap-x's own two mechanisms (see
        ``selfcap.skills.library.SkillLibrary`` and
        ``scripts/skill_library_compilation`` in cap-x): (a) cheap, regex-based
        top-level-``def`` extraction + occurrence counting (inherited
        as-is), and (b) this project's addition -- when a trial's code has
        *no* top-level function but a body pattern repeats across trials
        (e.g. always doing pick -> lift -> place in the same shape), the
        agent proposes a *new*, generalized helper function via
        ``llm_router.abstract_skill`` (mock or real model) and registers it.
        """
        new_names = skill_library.extract_from_code(code, task_name=task_name)
        promoted_now: list[str] = []
        for name in new_names:
            skill = skill_library.skills[name]
            if skill.occurrences >= min_occurrences and not skill.promoted:
                skill_library.promote(name)
                promoted_now.append(name)

        if new_names:
            return AbstractionResult(proposed=True, skill_name=new_names[0], promoted=bool(promoted_now))

        # No top-level function in this trial's code: ask the model to
        # propose one, generalized from the trial's control-flow shape.
        args = self.model_config.to_model_query_args()
        if self.model_config.is_mock:
            out = llm_router.abstract_skill(args, [], task_name=task_name, code=code)
            skill_library.add_skill(
                out["name"], out["code"], docstring=f"Abstracted from task '{task_name}'.", source_task=task_name
            )
            if skill_library.skills[out["name"]].occurrences >= min_occurrences:
                skill_library.promote(out["name"])
                return AbstractionResult(proposed=True, skill_name=out["name"], promoted=True)
            return AbstractionResult(proposed=True, skill_name=out["name"], promoted=False)

        prompt = [
            {
                "role": "system",
                "content": (
                    "You refactor successful robot-manipulation trial code into a "
                    "single, generalized, reusable Python function with a clear "
                    "name and Google-style docstring, parameterized so it can be "
                    "called for other objects/tasks. Output only one fenced "
                    "python code block containing the function definition."
                ),
            },
            {"role": "user", "content": [{"type": "text", "text": f"Task: {task_name}\n\nCode:\n```python\n{code}\n```"}]},
        ]
        out = query_model(args, prompt)
        from selfcap.skills.extractor import extract_functions

        funcs = extract_functions(_extract_code(out["content"])[0])
        if not funcs:
            return AbstractionResult(proposed=False)
        func = funcs[0]
        skill_library.add_skill(func["name"], func["code"], docstring=func["docstring"], source_task=task_name)
        promoted = skill_library.skills[func["name"]].occurrences >= min_occurrences
        if promoted:
            skill_library.promote(func["name"])
        return AbstractionResult(proposed=True, skill_name=func["name"], promoted=promoted)

    # ------------------------------------------------------------------
    # EvolveR-style experience distillation
    # ------------------------------------------------------------------
    def distill_experience(
        self,
        *,
        task_name: str,
        task_prompt: str,
        code: str,
        success: bool,
        error: str | None,
        trajectory_id: str,
        experience_manager: ExperienceManager,
    ):
        """Summarize a trajectory into a guiding/cautionary principle and store it."""
        if success:
            description = self._distill_text(
                DISTILL_GUIDING_PROMPT.format(task_description=task_prompt, code=code),
                fallback=(
                    f"When a manipulation task succeeds, following the standard "
                    f"approach-then-grasp-then-lift/place sequence with an explicit "
                    f"z_approach offset (as used in task '{task_name}') is reliable."
                ),
            )
            principle_type = "guiding"
        else:
            description = self._distill_text(
                DISTILL_CAUTIONARY_PROMPT.format(task_description=task_prompt, code=code, error=error or ""),
                fallback=(
                    f"Failures in tasks like '{task_name}' are often caused by skipping "
                    f"open_gripper()/z_approach before grasping, using an undefined "
                    f"variable name, or using half-extents instead of half-heights when "
                    f"computing a stacking placement height."
                ),
            )
            principle_type = "cautionary"

        return experience_manager.add_or_merge_principle(
            description=description,
            principle_type=principle_type,
            task_tags=[task_name],
            trajectory_id=trajectory_id,
            success=success,
        )

    def _distill_text(self, prompt_text: str, *, fallback: str) -> str:
        if self.model_config.is_mock:
            return fallback
        args = self.model_config.to_model_query_args()
        prompt = [
            {"role": "system", "content": "You write short, general, reusable lessons from robot-manipulation trials."},
            {"role": "user", "content": [{"type": "text", "text": prompt_text}]},
        ]
        out = query_model(args, prompt)
        return out["content"].strip()


__all__ = ["SummarizerAgent", "DebugResult", "AbstractionResult"]
