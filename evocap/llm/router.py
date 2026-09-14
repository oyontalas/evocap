"""Single entrypoint implementing :class:`evocap.core.LLMClient`.

Every agent (Executor, Evolver, experience/analysis) is constructed with one
of these and never imports ``real``/``mock`` directly, so switching the
whole system between offline-mock and real-ARK is a one-line change (or
``EVOCAP_MODEL=mock`` env var).
"""

from __future__ import annotations

from typing import Any

from evocap.llm.config import LLMConfig
from evocap.llm.mock import MockContext, MockLLMClient
from evocap.llm.real import RealLLMClient


class LLMRouter:
    def __init__(self, config: LLMConfig | None = None) -> None:
        self.config = config or LLMConfig()
        self._real = RealLLMClient(self.config) if not self.config.is_mock else None
        self._mock = MockLLMClient() if self.config.is_mock else None

    @property
    def is_mock(self) -> bool:
        return self.config.is_mock

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        mock_context: MockContext | None = None,
    ) -> str:
        if self.config.is_mock:
            assert self._mock is not None
            return self._mock.complete(
                messages,
                temperature=temperature or self.config.temperature,
                max_tokens=max_tokens or self.config.max_tokens,
                mock_context=mock_context,
            )
        assert self._real is not None
        return self._real.complete(messages, temperature=temperature, max_tokens=max_tokens)


__all__ = ["LLMRouter", "MockContext"]
