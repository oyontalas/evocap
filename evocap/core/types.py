"""Shared data types used across every EvoCAP component.

Kept dependency-free (stdlib only) so ``core`` never has to import from the
concrete subsystems (tools/skills/sandbox/evolver/executor/experience) that
depend on it: everything else may import ``core``, ``core`` imports nothing
of EvoCAP's own -- including no simulator/platform code, so even the generic
``TaskSpec`` shape below stores its env factory as an untyped ``Callable``
rather than importing a concrete env base class.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


# ---------------------------------------------------------------------------
# Atomic tool description (perception+action tools as interfaces the LLM can
# read docs for, but never touches raw data of).
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ToolSpec:
    """Self-describing metadata for one atomic tool function.

    A ``ToolSpec`` is the *interface contract* between the LLM (which only
    ever sees ``as_prompt_doc()``) and the Python runtime (which only ever
    calls ``fn`` through :class:`tools.base.ToolRegistry`). Neither
    side needs to know how the other is implemented.
    """

    name: str
    signature: str
    summary: str
    doc: str
    examples: tuple[str, ...] = ()
    level: int = 0  # atomic tools are always hierarchy level 0

    def as_prompt_doc(self) -> str:
        lines = [f"{self.name}{self.signature}", f"  {self.summary}"]
        if self.doc and self.doc.strip() != self.summary.strip():
            lines.append("  Doc:")
            lines.extend(f"    {ln}" for ln in self.doc.splitlines())
        if self.examples:
            lines.append("  Examples:")
            for ex in self.examples:
                lines.extend(f"    {ln}" for ln in ex.splitlines())
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Benchmark task descriptor
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TaskSpec:
    """Generic, platform-agnostic shape of one benchmark task.

    Lives in ``core`` (rather than the platform-specific top-level
    ``benchmark`` package that builds the concrete task registry on top of
    it) purely so
    core runtime code -- :class:`~evocap.agents.orchestrator.SelfImprovementLoop`
    -- can type-hint against ``TaskSpec`` without importing a concrete
    simulator/task registry. ``env_factory`` is intentionally an untyped
    ``Callable`` rather than e.g. ``Callable[..., BaseEnv]`` for the same
    reason: importing a concrete env base class here would reintroduce the
    exact platform coupling this split is meant to avoid.
    """

    name: str
    env_factory: Callable[..., Any]  # (seed, max_steps, *, enable_render=False) -> platform-specific env
    fallback_task_prompt: str
    max_steps: int = 1500
    difficulty: int = 1  # rough number of chained sub-goals, for reporting only

    # Explicit sim/real backend axis; concrete task registries set this
    # (e.g. ``"robosuite"``) rather than it being an implicit assumption
    # baked into paths/tool names.
    platform: str = ""

    # Skills persist under ``evocap/skills/<platform>/<skill_group>/`` (see
    # ``evocap.skills.library``). Defaults to ``name`` (one isolated folder
    # per task) when left unset, but tasks that are really one *category* of
    # task should set the same ``skill_group`` string so they explicitly
    # share/pool one skill library. Renaming/deleting a ``skill_group``
    # folder by hand still resets extraction from scratch, or lets you A/B
    # run with/without a skill library -- sharing is per-group, not global.
    skill_group: str | None = None

    def skill_key(self) -> str:
        return self.skill_group or self.name


# ---------------------------------------------------------------------------
# Sandbox execution
# ---------------------------------------------------------------------------


@dataclass
class LogEvent:
    """One structured, "key position" log line captured from sandboxed code.

    Key positions are marked by user/skill code calling the injected
    ``log(tag, **fields)`` helper (see ``evocap.sandbox``), not by parsing
    stdout after the fact.
    """

    tag: str
    fields: dict[str, Any]
    t: float = field(default_factory=time.time)


@dataclass
class ExecResult:
    ok: bool
    stdout: str
    stderr: str
    events: list[LogEvent] = field(default_factory=list)
    duration_s: float = 0.0
    result: Any = None


# ---------------------------------------------------------------------------
# Trajectories (EvolveR-style rollout -> store -> distill -> retrieve lifecycle)
# ---------------------------------------------------------------------------


@dataclass
class Trajectory:
    trajectory_id: str
    task_name: str
    seed: int
    code: str
    success: bool
    reward: float
    error: str | None
    events: list[LogEvent] = field(default_factory=list)
    num_attempts: int = 1
    skills_used: list[str] = field(default_factory=list)
    tools_used: list[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)

    @property
    def first_attempt_success(self) -> bool:
        return self.success and self.num_attempts == 1


class PrincipleKind(str, Enum):
    GUIDING = "guiding"
    CAUTIONARY = "cautionary"


# ---------------------------------------------------------------------------
# Skills (hierarchical, governed skill library)
# ---------------------------------------------------------------------------


class SkillKind(str, Enum):
    """What a :class:`SkillRecord` actually *is*.

    ``skill`` is deliberately an abstract concept: it can be executable
    Python code (``CODE``, the original notion -- a constructor-injected
    class + ``__call__``), or a pure natural-language principle/experience
    with no associated code (``TEXT``, e.g. a distilled "always retract
    after placing" lesson) that only ever guides the Executor LLM's
    generation, never gets instantiated or exec'd. Both kinds share one
    store, one persistence format, and one credit-assignment mechanism
    (``trial_successes``/``trial_attempts``) so the system is compatible
    with either without a second, parallel bookkeeping path.
    """

    CODE = "code"
    TEXT = "text"


class SkillStatus(str, Enum):
    CANDIDATE = "candidate"   # proposed, not yet verified for robustness
    VERIFIED = "verified"     # passed repeated-trial robustness check
    STABLE = "stable"         # verified + reused across >=2 tasks
    DEPRECATED = "deprecated"  # superseded by a merge/rewrite


@dataclass
class SkillDoc:
    """The mandatory structured header every skill must carry.

    Rendered as the skill module's own docstring, so it is simultaneously:
      - the prompt text shown to the LLM (``SkillDoc.render()``)
      - a real Python docstring the interpreter/IDE understands
    without a second, separate description format to keep in sync.

    ``tests`` is prose (methodology: which seeds/tasks to re-run, what
    success threshold counts as passing). ``examples`` holds concrete,
    doctest-style input/output snippets -- a fixed, checkable expectation
    distinct from the trial-based robustness check ``tests`` describes.
    """

    purpose: str
    usage: str
    tests: str
    examples: tuple[str, ...] = ()

    def render(self) -> str:
        parts = [
            f"Purpose:\n{self.purpose.strip()}\n",
            f"Usage:\n{self.usage.strip()}\n",
        ]
        if self.examples:
            examples_block = "\n".join(self.examples).strip()
            parts.append(f"Examples:\n{examples_block}\n")
        parts.append(f"Tests:\n{self.tests.strip()}\n")
        return "\n".join(parts)


@dataclass
class SkillRecord:
    name: str  # snake_case; also the importable module/package name
    code: str  # full `class ClassName: ...` source, docstring included; "" for TEXT-kind
    doc: SkillDoc
    class_name: str = ""  # PascalCase name of the class defined in `code`; unused for TEXT-kind
    dependencies: tuple[str, ...] = ()  # constructor-param names: skills/tools this depends on
    level: int = 1  # 1 + max(level of dependencies); atomic tools are 0; always 0 for TEXT-kind
    status: SkillStatus = SkillStatus.CANDIDATE
    occurrences: int = 1
    source_tasks: tuple[str, ...] = ()
    trial_successes: int = 0
    trial_attempts: int = 0
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    platform: str = ""  # task+platform combo the skill was named/persisted under
    predefined: bool = False  # hand-authored atomic skill; Evolver may not modify/deprecate it
    kind: SkillKind = SkillKind.CODE
    principle_kind: PrincipleKind | None = None  # only set when kind == SkillKind.TEXT

    @property
    def success_rate(self) -> float | None:
        if self.trial_attempts == 0:
            return None
        return self.trial_successes / self.trial_attempts

    @property
    def laplace_score(self) -> float:
        """Laplace-smoothed empirical success rate, used to rank TEXT-kind
        principles for retrieval (mirrors the credit-assignment idea
        EvolveR's ``reward_experience.py`` applies to retrieval-vs-outcome
        scoring): unlike ``success_rate``, this never returns ``None`` and
        starts at 0.5 with zero evidence rather than being undefined."""
        return (self.trial_successes + 1) / (self.trial_attempts + 2)


__all__ = [
    "ToolSpec",
    "TaskSpec",
    "LogEvent",
    "ExecResult",
    "Trajectory",
    "PrincipleKind",
    "SkillKind",
    "SkillStatus",
    "SkillDoc",
    "SkillRecord",
]
