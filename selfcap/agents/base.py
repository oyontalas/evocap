"""Shared config/plumbing for the executor/summarizer agents.

Both agents wrap the same underlying model-query mechanism
(``selfcap.llm.router``, which itself wraps cap-x's copied
``selfcap.llm.client`` or the offline mock). This module just holds the
small amount of config both share.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from selfcap.llm.client import ModelQueryArgs

CODEGEN_SYSTEM_PROMPT = (
    "You are a helpful assistant that generates Python code to directly "
    "solve a robot manipulation task. Only write executable Python code; "
    "you may include brief comments, but do not wrap prose explanations "
    "around the code block."
)

DEBUG_SYSTEM_PROMPT = (
    "You are a careful code reviewer and debugger for robot-manipulation "
    "Python code. Given a task, the API available, code that failed, and "
    "its error output, you rewrite the code to fix the bug. Only write "
    "executable Python code; you may include brief comments."
)


def build_codegen_prompt(
    *,
    system_prompt: str,
    task_prompt: str,
    api_docs: str,
    skill_docs: str = "",
    experience_text: str = "",
    error_feedback: str | None = None,
    previous_code: str | None = None,
) -> list[dict]:
    """Shared user-prompt assembly for both fresh generation and debugging.

    Mirrors cap-x's ``CodeExecutionEnvBase._get_complete_prompt`` (task text
    + concatenated API docs), extended with this project's skill-library and
    experience-principle context blocks, and (when debugging) the failing
    code + its error output.
    """
    sections = [task_prompt.strip(), f"APIs:\n{api_docs.strip()}"]
    if skill_docs.strip():
        sections.append(skill_docs.strip())
    if experience_text.strip():
        sections.append(experience_text.strip())
    if error_feedback:
        sections.append(
            "Previous code:\n"
            f"```python\n{previous_code}\n```\n"
            f"Error:\n{error_feedback}\n"
            "Write corrected code that fixes this error."
        )
    user_text = "\n\n".join(sections)
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": [{"type": "text", "text": user_text}]},
    ]


@dataclass
class AgentModelConfig:
    """Model-query configuration shared by ExecutorAgent/SummarizerAgent.

    Defaults to the offline mock (``model="mock"``) so the basic experiment
    runs with no network/API key. Point this at a real OpenAI-compatible
    endpoint by setting ``model`` to a real model name and ``server_url`` /
    ``api_key`` accordingly (or via ``SELFCAP_MODEL`` / ``SELFCAP_SERVER_URL``
    / ``SELFCAP_API_KEY`` env vars) -- see README.
    """

    model: str = os.environ.get("SELFCAP_MODEL", "mock")
    server_url: str = os.environ.get(
        "SELFCAP_SERVER_URL", "https://api.openai.com/v1/chat/completions"
    )
    api_key: str | None = os.environ.get("SELFCAP_API_KEY")
    temperature: float = 0.4
    max_tokens: int = 4096
    reasoning_effort: str = "medium"
    debug: bool = False

    def to_model_query_args(self) -> ModelQueryArgs:
        return ModelQueryArgs(
            model=self.model,
            server_url=self.server_url,
            api_key=self.api_key,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            reasoning_effort=self.reasoning_effort,
            debug=self.debug,
        )

    @property
    def is_mock(self) -> bool:
        return self.model == "mock"


__all__ = ["AgentModelConfig"]
