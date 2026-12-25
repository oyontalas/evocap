"""Base agent class for the SeCAP multi-agent framework.

All agents (Executor, Summarizer, etc.) inherit from :class:`BaseAgent`,
which provides:
- LLM querying via the shared ``secap.llm.client`` module.
- A common ``AgentResponse`` dataclass for structured outputs.
- Access to the evolving skill library.
- Prompt construction helpers.

The design closely follows CaP-X's trial execution pattern, where the LLM
generates code that is executed in a sandbox with access to environment APIs.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any

from secap.llm.client import ModelQueryArgs, query_model
from secap.skills.library import SkillLibrary


@dataclass
class AgentResponse:
    """Structured response from an agent's LLM call.

    Attributes:
        code: Generated or modified Python code (may be empty for analysis-only responses).
        reasoning: The model's reasoning / chain-of-thought text.
        raw_response: The full raw response from the LLM.
        success: Whether the agent considers its task successful.
        error: Error message if the agent failed.
        metadata: Additional agent-specific metadata.
    """

    code: str = ""
    reasoning: str = ""
    raw_response: str = ""
    success: bool = False
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseAgent:
    """Base class for all SeCAP agents.

    Provides shared infrastructure for LLM interaction, skill library access,
    and prompt construction.  Subclasses implement :meth:`build_prompt` and
    :meth:`run` to define agent-specific behavior.

    Args:
        query_args: LLM query configuration (model, server URL, temperature, etc.).
        skill_library: Shared skill library for reading/writing reusable skills.
        name: Human-readable agent name for logging.
    """

    def __init__(
        self,
        query_args: ModelQueryArgs,
        skill_library: SkillLibrary | None = None,
        name: str = "BaseAgent",
    ) -> None:
        self.query_args = query_args
        self.skill_library = skill_library or SkillLibrary()
        self.name = name
        self._conversation_history: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Prompt construction
    # ------------------------------------------------------------------

    def build_prompt(self, **kwargs: Any) -> list[dict[str, Any]]:
        """Build the message list for the LLM.

        Subclasses must override this to construct task-specific prompts.

        Returns:
            List of message dicts with ``role`` and ``content`` keys.
        """
        raise NotImplementedError("Subclasses must implement build_prompt()")

    def get_skill_library_docs(self) -> str:
        """Return formatted documentation of promoted skills for prompt inclusion.

        Returns:
            Markdown-formatted string describing available skills.
        """
        if self.skill_library is None:
            return "No skill library available."
        return self.skill_library.get_skill_docs()

    def get_api_docs(self, env: Any) -> str:
        """Extract API documentation from the environment's tool APIs.

        Args:
            env: A :class:`secap.envs.tasks.base.CodeExecutionEnvBase` instance.

        Returns:
            Aggregated API documentation string.
        """
        if not hasattr(env, "_apis"):
            return "No APIs available."
        docs = []
        for _name, api in env._apis.items():
            text = api.combined_doc()
            docs.append(f"\n{text.strip()}")
        return "\n".join(docs)

    # ------------------------------------------------------------------
    # LLM interaction
    # ------------------------------------------------------------------

    def _query(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        """Query the LLM with the given messages.

        Uses :func:`secap.llm.client.query_model` which sends an OpenAI-compatible
        POST request to the configured ``server_url``.

        Args:
            messages: List of message dicts (role + content).

        Returns:
            Dict with keys ``content`` (str) and ``reasoning`` (str | None).
        """
        response = query_model(
            self.query_args,
            messages,
        )
        return response

    def query(self, messages: list[dict[str, Any]]) -> str:
        """Public query method with conversation history tracking.

        Args:
            messages: List of message dicts.

        Returns:
            The raw text content from the LLM response.
        """
        # Track conversation for multi-turn interactions
        self._conversation_history.extend(messages)
        response = self._query(messages)
        # query_model returns a dict with 'content' and 'reasoning' keys
        content = response["content"] if isinstance(response, dict) else str(response)
        self._conversation_history.append({"role": "assistant", "content": content})
        return content

    # ------------------------------------------------------------------
    # Conversation management
    # ------------------------------------------------------------------

    def reset_conversation(self) -> None:
        """Clear the conversation history."""
        self._conversation_history = []

    def get_conversation_history(self) -> list[dict[str, Any]]:
        """Return the current conversation history."""
        return list(self._conversation_history)

    # ------------------------------------------------------------------
    # Main entry point (to be overridden by subclasses)
    # ------------------------------------------------------------------

    def run(self, **kwargs: Any) -> AgentResponse:
        """Execute the agent's task.

        Subclasses must override this method.

        Returns:
            :class:`AgentResponse` with the agent's output.
        """
        raise NotImplementedError("Subclasses must implement run()")

    # ------------------------------------------------------------------
    # Logging helpers
    # ------------------------------------------------------------------

    def _log(self, message: str, level: str = "INFO") -> None:
        """Print a timestamped log message.

        Args:
            message: The message to log.
            level: Log level string (INFO, WARNING, ERROR, etc.).
        """
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{timestamp}] [{self.name}] [{level}] {message}")

    def _save_artifact(self, path: str, content: str) -> None:
        """Save an artifact (code, logs, etc.) to disk.

        Args:
            path: File path to save to.
            content: Text content to write.
        """
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(content)
        self._log(f"Saved artifact to {path}")

    def _save_json(self, path: str, data: Any) -> None:
        """Save a JSON artifact to disk.

        Args:
            path: File path to save to.
            data: Data to serialize as JSON.
        """
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(data, f, indent=2, default=str)
        self._log(f"Saved JSON artifact to {path}")
