"""Dispatch a query to either the real cap-x-derived LLM client or the mock.

The CaP-X client and offline mock have separate implementations.
"""

from __future__ import annotations

from typing import Any

from selfcap.llm.client import ModelQueryArgs, query_model
from selfcap.llm.mock import MockContext, MockLLM

_mock_llm = MockLLM()


def is_mock(args: ModelQueryArgs) -> bool:
    return args.model == "mock"


def query(args: ModelQueryArgs, prompt: list[dict], *, mock_ctx: MockContext | None = None) -> dict[str, Any]:
    """Query a model for code generation.

    If ``args.model == "mock"``, dispatches to :class:`MockLLM` using
    ``mock_ctx`` (required in that case). Otherwise forwards to the real
    OpenAI-compatible client copied from cap-x.
    """
    if is_mock(args):
        if mock_ctx is None:
            raise ValueError("mock_ctx is required when args.model == 'mock'")
        return _mock_llm.generate_code(mock_ctx)
    return query_model(args, prompt)


def debug_fix(
    args: ModelQueryArgs,
    prompt: list[dict],
    *,
    failing_code: str,
    mock_ctx: MockContext | None = None,
) -> dict[str, Any]:
    if is_mock(args):
        if mock_ctx is None:
            raise ValueError("mock_ctx is required when args.model == 'mock'")
        return _mock_llm.debug_fix(mock_ctx, failing_code)
    return query_model(args, prompt)


def abstract_skill(
    args: ModelQueryArgs,
    prompt: list[dict],
    *,
    task_name: str,
    code: str,
) -> dict[str, Any]:
    if is_mock(args):
        return _mock_llm.abstract_skill(task_name, code)
    return query_model(args, prompt)


__all__ = ["query", "debug_fix", "abstract_skill", "is_mock"]
