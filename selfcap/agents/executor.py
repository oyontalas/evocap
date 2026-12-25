"""ExecutorAgent: generates Python code to solve a manipulation task.

Per the project brief, this agent's design starts from cap-x's own
code-generation approach (see ``selfcap.envs.trial._query_initial_code`` /
``selfcap.envs.launch``, copied directly from cap-x): a system prompt telling
the model it writes Python directly against the perception/control API, a
user prompt containing the task goal + API docs, and (in this project's
self-improving extension) two additional context blocks cap-x's base loop
doesn't have:

  1. The evolving skill library's promoted skills
     (``selfcap.skills.SkillLibrary.get_skill_docs()``) -- functions the
     ``SummarizerAgent`` has abstracted from prior successful trials, which
     the executor can call directly as if they were part of the API.
  2. Retrieved experience principles
     (``selfcap.experience.ExperienceManager.get_context_text()``) --
     EvolveR-style guiding/cautionary text distilled from prior trajectories.

The ExecutorAgent only *generates* code; per the project brief, deciding how
to fix a failed attempt is the ``SummarizerAgent``'s job (see
``selfcap.agents.summarizer.SummarizerAgent.debug_fix``), keeping "write new
code" and "improve code that errored" as clearly separated responsibilities.
"""

from __future__ import annotations

from dataclasses import dataclass

from selfcap.agents.base import CODEGEN_SYSTEM_PROMPT, AgentModelConfig, build_codegen_prompt
from selfcap.llm import router as llm_router
from selfcap.llm.mock import MockContext
from selfcap.utils.launch_utils import _extract_code


@dataclass
class GenerationResult:
    code: str
    raw_response: str
    reasoning: str | None
    prompt: list[dict]


class ExecutorAgent:
    def __init__(self, model_config: AgentModelConfig | None = None) -> None:
        self.model_config = model_config or AgentModelConfig()

    def generate_code(
        self,
        *,
        task_name: str,
        task_prompt: str,
        api_docs: str,
        skill_docs: str = "",
        experience_text: str = "",
        mock_context: MockContext | None = None,
    ) -> GenerationResult:
        """Generate initial code for a fresh trial."""
        prompt = build_codegen_prompt(
            system_prompt=CODEGEN_SYSTEM_PROMPT,
            task_prompt=task_prompt,
            api_docs=api_docs,
            skill_docs=skill_docs,
            experience_text=experience_text,
        )
        args = self.model_config.to_model_query_args()
        if mock_context is not None:
            mock_context.hint_text = f"{skill_docs}\n{experience_text}"
        out = llm_router.query(args, prompt, mock_ctx=mock_context)
        code = _extract_code(out["content"])[0]
        return GenerationResult(code=code, raw_response=out["content"], reasoning=out.get("reasoning"), prompt=prompt)


__all__ = ["ExecutorAgent", "GenerationResult"]
