"""ExecutorAgent: the "high-level planning" half of the project's core loop
(plans are generated on the fly by an LLM).

Reads whatever the current state of the world provides -- the skill
library's hierarchy-ordered docs (which already cover every atomic
control/perception tool via its L1 wrapper skill) and retrieved TEXT-kind
principles -- and turns a task prompt into runnable code. Never touches the
skill library directly (only its rendered doc/text), keeping the "only
depend downward" boundary between agents and stores.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from evocap.core.interfaces import ExecutorInterface, LLMClient
from evocap.executor.codeutils import extract_code
from evocap.llm.mock import MockContext
from evocap.prompts.executor import build_codegen_messages, build_debug_messages

IOLogger = Callable[[dict[str, Any]], None]


class ExecutorAgent(ExecutorInterface):
    def __init__(
        self,
        llm: LLMClient,
        *,
        temperature: float = 0.3,
        max_tokens: int = 128_000,
        io_logger: IOLogger | None = None,
        planning_guidance: str = "",
    ) -> None:
        # 128,000 is this Volcengine ARK endpoint's actual hard ceiling for
        # ``max_tokens`` (confirmed empirically -- see ``LLMConfig``'s
        # ``max_tokens`` docstring for why this is *not* GLM-5.2's own
        # documented 131,072-token limit, which is for a different route).
        # There's no need to be stingier than that real ceiling: a small
        # ``max_tokens`` budget lets a reasoning model spend its *entire*
        # budget on internal <think> tokens before ever emitting the actual
        # code, especially for harder tasks (e.g. cube_tower's 3-cube plan)
        # -- that silently comes back as empty ``content`` (see
        # ``RealLLMClient.complete``, single attempt, no retry -- see its
        # docstring), which ``extract_code`` then turns into an empty,
        # silently-"successful" no-op program rather than a raised error.
        # This default overrides ``LLMConfig.max_tokens`` for every Executor
        # call (``RealLLMClient.complete`` only falls back to ``LLMConfig``'s
        # value when ``max_tokens`` is left ``None``, which never happens
        # here) -- keep the two in sync if either changes.
        self.llm = llm
        self.planning_guidance = planning_guidance
        self.temperature = temperature
        self.max_tokens = max_tokens
        # ``io_logger``, if given, is called with the *exact* messages sent
        # to the LLM and its raw (pre-``extract_code``) response for every
        # single call -- the Executor's real input/output, as opposed to
        # the aggregate stats (success/reward/duration) a caller like
        # ``SelfImprovementLoop`` otherwise records. Without this there was
        # previously no way to inspect what a trial's Executor actually saw
        # or said, especially for frozen/validation trials, which don't
        # persist anything else to disk at all (``ExperienceManager.save()``
        # is skipped when ``freeze=True``). See ``SelfImprovementLoop.
        # _log_executor_io`` for the concrete file-backed implementation.
        self.io_logger = io_logger

    def generate_code(
        self,
        *,
        task_name: str,
        task_prompt: str,
        skill_docs: str,
        experience_text: str,
        mock_context: MockContext | None = None,
    ) -> str:
        messages = build_codegen_messages(
            task_name=task_name,
            task_prompt=task_prompt,
            skill_docs=skill_docs,
            experience_text=experience_text,
        )
        response = self._complete(messages, mock_context)
        code = extract_code(response)
        self._log_io(mode="codegen", task_name=task_name, messages=messages, response=response, code=code)
        return code

    def debug_fix(
        self,
        *,
        task_name: str,
        task_prompt: str,
        skill_docs: str,
        failing_code: str,
        error_feedback: str,
        mock_context: MockContext | None = None,
    ) -> str:
        messages = build_debug_messages(
            task_name=task_name,
            task_prompt=task_prompt,
            skill_docs=skill_docs,
            failing_code=failing_code,
            error_feedback=error_feedback,
        )
        response = self._complete(messages, mock_context)
        code = extract_code(response)
        self._log_io(mode="debug_fix", task_name=task_name, messages=messages, response=response, code=code)
        return code

    def _complete(self, messages: list[dict], mock_context: MockContext | None) -> str:
        if self.planning_guidance:
            messages[0]["content"] += " " + self.planning_guidance
        try:
            return self.llm.complete(
                messages, temperature=self.temperature, max_tokens=self.max_tokens, mock_context=mock_context
            )
        except TypeError:
            # Real LLMClient implementations don't accept mock_context.
            return self.llm.complete(messages, temperature=self.temperature, max_tokens=self.max_tokens)

    def _log_io(self, **record: Any) -> None:
        if self.io_logger is None:
            return
        try:
            self.io_logger(record)
        except Exception:  # noqa: BLE001
            # Logging must never be the reason a trial fails.
            pass


__all__ = ["ExecutorAgent", "IOLogger"]
