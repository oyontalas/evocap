"""Transparent, global-toggle context for per-skill call I/O logging.

Lives in ``core`` (not ``sandbox``/``skills``) so both
``evocap.sandbox.InProcessSandbox`` (which turns the toggle on/off for the
duration of one ``exec()`` call) and ``evocap.skills.SkillLibrary`` (which
reads it while wrapping every instantiated skill) can depend on it without
either importing the other.

Using a ``ContextVar`` (not a plain module-level global) means the toggle is
implicitly *invisible* to the LLM-generated code being executed: nothing
about it is bound into the sandbox namespace, no skill signature changes,
and it correctly isolates concurrent/nested ``exec()`` calls (e.g. if a
future subprocess/thread-pool sandbox runs trials concurrently) from each
other.
"""

from __future__ import annotations

from contextvars import ContextVar, Token

from evocap.core.types import LogEvent

_ENABLED: ContextVar[bool] = ContextVar("evocap_skill_io_logging_enabled", default=False)
_SINK: ContextVar[list[LogEvent] | None] = ContextVar("evocap_skill_io_logging_sink", default=None)


def is_enabled() -> bool:
    return _ENABLED.get()


def current_sink() -> list[LogEvent] | None:
    return _SINK.get()


def set_context(enabled: bool, sink: list[LogEvent] | None) -> tuple[Token, Token]:
    """Activate (or explicitly deactivate) skill I/O logging for the
    duration of the caller's ``try``/``finally`` block. Returns an opaque
    token pair for :func:`reset_context`."""
    return _ENABLED.set(enabled), _SINK.set(sink)


def reset_context(tokens: tuple[Token, Token]) -> None:
    enabled_token, sink_token = tokens
    _ENABLED.reset(enabled_token)
    _SINK.reset(sink_token)


__all__ = ["is_enabled", "current_sink", "set_context", "reset_context"]
