"""Abstract interfaces every EvoCAP subsystem is built behind.

This is the interface-based backbone the project needs: every concrete
implementation (mock LLM vs real LLM, in-process sandbox vs subprocess
sandbox, JSON skill store vs a future DB-backed one, ...) is swappable
behind one of these Protocols/ABCs without touching callers. Only
``evocap.core`` may be imported here -- see ``core/types.py`` docstring for
the "only depend downward" rule this enforces on the package graph.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Protocol, runtime_checkable

from evocap.core.types import ExecResult, PrincipleKind, SkillRecord, ToolSpec, Trajectory


@runtime_checkable
class LLMClient(Protocol):
    """Anything that can turn a chat-style prompt into text.

    Both the real ARK/OpenAI-compatible client (``evocap.llm.router``) and
    the offline ``evocap.llm.mock`` implement exactly this, so every agent
    (:class:`Executor`, :class:`Evolver`) is written against ``LLMClient``
    and never against a concrete provider.
    """

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 4096,
    ) -> str: ...


class ToolInterface(ABC):
    """One atomic, hand-registered perception/action tool.

    Wraps a plain Python callable with a :class:`ToolSpec` the LLM can read.
    Generated/skill code calls ``tool.fn(...)`` (usually bound directly into
    the exec namespace under ``tool.spec.name``) -- the LLM only ever sees
    ``spec.as_prompt_doc()``, never the implementation.
    """

    spec: ToolSpec

    @abstractmethod
    def fn(self, *args: Any, **kwargs: Any) -> Any: ...


class SkillLibraryInterface(ABC):
    """Governed, hierarchical store of reusable skills.

    A "skill" is deliberately an abstract concept covering both executable
    ``CODE`` (a constructor-injected class) and pure natural-language
    ``TEXT`` (a distilled guiding/cautionary principle with no associated
    code) -- see :class:`~evocap.core.types.SkillKind`. Both kinds share one
    store and one governance/persistence path.
    """

    @abstractmethod
    def get(self, name: str) -> SkillRecord | None: ...

    @abstractmethod
    def search_similar(self, query: str, top_k: int = 5) -> list[tuple[SkillRecord, float]]:
        """Similarity-ranked CODE-kind candidates, used by the Evolver's
        create-vs-modify decision."""

    @abstractmethod
    def usable_skills(self, min_status: SkillRecord | None = None) -> list[SkillRecord]: ...

    @abstractmethod
    def get_skill_docs(self) -> str:
        """Formatted, hierarchy-ordered docs (doc text only, never source
        code -- the per-skill ``SkillDoc`` header *is* what the LLM needs,
        the ``code`` body is only ever exec'd, not shown) for every usable
        CODE-kind skill, unfiltered."""

    @abstractmethod
    def inject_into_namespace(
        self, namespace: dict[str, Any], atomic_tools: dict[str, Any] | None = None
    ) -> list[str]:
        """Bind each usable CODE-kind skill's **class** (never a pre-built
        instance) into ``namespace``, keyed by its PascalCase ``class_name``
        -- the caller (LLM-generated code) is responsible for constructing
        an instance itself via constructor injection before calling it,
        except for any constructor parameter whose name matches a key in
        ``atomic_tools`` (name -> real callable), which is auto-filled when
        omitted so the raw tool interface never needs to be known/named by
        the LLM. Returns each bound skill's record ``name`` (not the
        namespace key, which is its ``class_name``)."""

    @abstractmethod
    def upsert(self, record: SkillRecord) -> None: ...

    @abstractmethod
    def upsert_principle(
        self,
        text: str,
        principle_kind: PrincipleKind,
        *,
        task_name: str,
        platform: str = "",
        source_trajectory_id: str = "",
        similarity_threshold: float = 0.75,
    ) -> SkillRecord:
        """Create-or-merge one TEXT-kind principle for ``task_name``."""

    @abstractmethod
    def retrieve_principles(self, query: str, top_k: int = 4) -> tuple[str, list[str]]:
        """Returns (formatted context text, record names used) for
        retrieval-before-generation over TEXT-kind principles."""

    @abstractmethod
    def record_principle_outcome(self, names: list[str], *, success: bool) -> None: ...

    @abstractmethod
    def save(self) -> None: ...


class SandboxInterface(ABC):
    """Isolated execution of LLM/skill-generated code."""

    @abstractmethod
    def run(
        self, code: str, namespace: dict[str, Any], *, timeout_s: float = 60.0, enable_skill_logging: bool = False
    ) -> ExecResult: ...


class TrajectoryStoreInterface(ABC):
    """Persistent log of raw execution trajectories, mined in bulk by
    offline/batch analysis (:class:`~evocap.experience.analysis.TrajectoryAnalyzer`).

    Real-time principle distillation/retrieval lives on
    :class:`SkillLibraryInterface` (TEXT-kind records) instead -- this store
    is trajectory-history-only.
    """

    @abstractmethod
    def add_trajectory(self, trajectory: Trajectory) -> None: ...

    @abstractmethod
    def recent_trajectories(self, task_name: str | None = None, limit: int = 200) -> list[Trajectory]: ...

    @abstractmethod
    def save(self) -> None: ...


class ExecutorInterface(ABC):
    """Generates runnable code given a task + all available context.

    Deliberately takes no ``tool_docs``/raw-atomic-tool-doc parameter --
    every atomic control/perception tool this project ships already has a
    thin L1 skill wrapper of the same name in the skill library (see
    ``evocap/skills/<platform>/<skill_group>/``), so a separate "Atomic
    Tools" prompt section would just repeat the same names/signatures a
    second time. The raw tools are still bound into the sandbox namespace
    (see ``SelfImprovementLoop.run_trial``'s ``fresh_namespace``) so skill
    constructors can be dependency-injected with them; the Executor LLM
    itself only ever reads ``skill_docs``.
    """

    @abstractmethod
    def generate_code(
        self,
        *,
        task_name: str,
        task_prompt: str,
        skill_docs: str,
        experience_text: str,
    ) -> str: ...

    @abstractmethod
    def debug_fix(
        self,
        *,
        task_name: str,
        task_prompt: str,
        skill_docs: str,
        failing_code: str,
        error_feedback: str,
    ) -> str: ...


class EvolverInterface(ABC):
    """Maintains the skill library from execution outcomes."""

    @abstractmethod
    def review_trajectory(self, trajectory: Trajectory, *, library: SkillLibraryInterface) -> Any:
        """Post-trial hook: decide create/modify/reject a candidate skill."""

    @abstractmethod
    def verify_skill(
        self,
        record: SkillRecord,
        *,
        num_trials: int,
        run_trial_fn: Any,
    ) -> SkillRecord:
        """Re-run a candidate skill ``num_trials`` times to measure
        robustness before promotion."""


__all__ = [
    "LLMClient",
    "ToolInterface",
    "SkillLibraryInterface",
    "SandboxInterface",
    "TrajectoryStoreInterface",
    "ExecutorInterface",
    "EvolverInterface",
]
