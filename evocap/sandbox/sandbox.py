"""Sandboxed execution of LLM/skill-generated Python code.

Implements :class:`evocap.core.SandboxInterface`. "Sandboxed" here means:
isolated stdout/stderr capture, a bounded wall-clock timeout, and a
structured, queryable log of "key position" events -- not OS-level process
isolation (the code still runs in-process against the live MuJoCo env, since
that's what the atomic tools are bound to). See ``README.md`` for the
tradeoff and how to swap in a subprocess-based sandbox behind the same
interface if stronger isolation is needed later.
"""

from __future__ import annotations

import contextlib
import io
import signal
import sys
import time
import traceback
from typing import Any

from evocap.core import skill_io_logging
from evocap.core.interfaces import SandboxInterface
from evocap.core.types import ExecResult, LogEvent


class _Tee(io.TextIOBase):
    def __init__(self, *streams: Any) -> None:
        self.streams = streams

    def write(self, s: str) -> int:
        for st in self.streams:
            st.write(s)
        return len(s)

    def flush(self) -> None:
        for st in self.streams:
            st.flush()


class _Timeout(Exception):
    pass


@contextlib.contextmanager
def _alarm_timeout(seconds: float):
    """Best-effort wall-clock timeout using SIGALRM.

    Only works on Unix and only from the main thread; silently disables
    itself otherwise (e.g. when the orchestrator is run inside a worker
    thread) rather than raising, since a missing timeout is a much smaller
    problem than an unrelated crash in the training loop.
    """
    if not hasattr(signal, "SIGALRM"):
        yield
        return

    def _handler(signum: int, frame: Any) -> None:
        raise _Timeout(f"Sandbox execution exceeded {seconds}s")

    try:
        old = signal.signal(signal.SIGALRM, _handler)
    except ValueError:
        yield
        return
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def make_log_fn(events: list[LogEvent]) -> Any:
    """Build the ``log(tag, **fields)`` helper injected into every sandbox
    namespace, so generated/skill code can emit structured "key position"
    log lines instead of raw prints.

    Which positions are "key" is a judgment call generated/skill code makes
    itself (an LLM writing the code decides where to call ``log(...)``,
    e.g. after each grasp/placement) -- the sandbox's only job is to capture
    those calls into structured, machine-readable events instead of raw
    print text, so ``evocap.experience.analysis`` can mine them in bulk
    later without re-parsing stdout.
    """

    def log(tag: str, **fields: Any) -> None:
        events.append(LogEvent(tag=tag, fields=fields))

    return log


class InProcessSandbox(SandboxInterface):
    def run(
        self, code: str, namespace: dict[str, Any], *, timeout_s: float = 60.0, enable_skill_logging: bool = False
    ) -> ExecResult:
        events: list[LogEvent] = []
        namespace.setdefault("log", make_log_fn(events))
        namespace.setdefault("RESULT", None)
        namespace.setdefault("__name__", "__main__")

        stdout_buf, stderr_buf = io.StringIO(), io.StringIO()
        ok = True
        start = time.time()
        # ``enable_skill_logging`` shares the same ``events`` list ``log()``
        # already appends to, so both key-position ``log(...)`` calls and
        # per-skill-call ``LogEvent(tag="skill_io", ...)`` entries (appended
        # by ``SkillLibrary``'s injection-layer proxy, see
        # ``evocap.core.skill_io_logging``) end up in one combined,
        # chronologically-ordered event stream on ``ExecResult.events``.
        tokens = skill_io_logging.set_context(enable_skill_logging, events if enable_skill_logging else None)
        try:
            with _alarm_timeout(timeout_s), contextlib.redirect_stdout(
                _Tee(stdout_buf)
            ), contextlib.redirect_stderr(_Tee(stderr_buf)):
                exec(code, namespace, namespace)  # noqa: S102
        except _Timeout:
            ok = False
            stderr_buf.write(f"TimeoutError: execution exceeded {timeout_s}s\n")
        except BaseException:
            ok = False
            traceback.print_exc(file=stderr_buf)
        finally:
            skill_io_logging.reset_context(tokens)
        duration = time.time() - start

        return ExecResult(
            ok=ok,
            stdout=stdout_buf.getvalue(),
            stderr=stderr_buf.getvalue(),
            events=events,
            duration_s=duration,
            result=namespace.get("RESULT"),
        )


__all__ = ["InProcessSandbox", "make_log_fn"]
