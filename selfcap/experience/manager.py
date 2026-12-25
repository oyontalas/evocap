"""Local, JSON-backed experience lifecycle manager (EvolveR-inspired).

EvolveR's self-improvement loop (see ``EvolveR/evolver/experience/``) is:

    rollout -> store trajectory -> reflect (distill principles) -> VDB
        ^                                                            |
        +------------- retrieve principles for next rollout <--------+

This module reproduces that lifecycle -- ``Trajectory``/``Principle``
records, Laplace-smoothed metric scores, retrieval-before-generation,
distill-after-rollout, and dedup-by-merging semantically similar principles
-- against a local JSON store + TF-IDF retrieval
(:mod:`selfcap.experience.embeddings`) instead of EvolveR's Milvus server,
per this project's "lean, dependency-light" basic-experiment scope.

Differences from EvolveR, and why:
  - EvolveR's agent is a text/search ReAct loop; ours generates and runs
    *code* against a robot-manipulation environment. Principles here are
    still natural-language guidance (so they generalize across tasks/APIs),
    but trajectories additionally carry the generated code, reward, and
    stderr, which the ``SummarizerAgent`` uses when distilling.
  - Principles are also tagged with the *skill* function name(s) they most
    relate to (if any), letting retrieval jointly surface "use skill X" +
    "watch out for Y" guidance for the executor's prompt.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from selfcap.experience.embeddings import TextIndex

PrincipleType = Literal["guiding", "cautionary"]

# Laplace smoothing constant, matching EvolveR's (success+1)/(usage+2) score.
_LAPLACE_PRIOR = 1


@dataclass
class Trajectory:
    trajectory_id: str
    task_name: str
    code: str
    success: bool
    reward: float
    error: str | None
    timestamp: float = field(default_factory=time.time)


@dataclass
class Principle:
    principle_id: str
    type: PrincipleType
    description: str
    task_tags: list[str] = field(default_factory=list)
    related_skills: list[str] = field(default_factory=list)
    usage_count: int = 0
    success_count: int = 0
    trajectory_ids: list[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)

    @property
    def metric_score(self) -> float:
        """Laplace-smoothed success rate, as in EvolveR's reflection step."""
        return (self.success_count + _LAPLACE_PRIOR) / (self.usage_count + 2 * _LAPLACE_PRIOR)


class ExperienceManager:
    """Persists trajectories + principles; retrieves guidance for new tasks."""

    DEFAULT_PATH = Path(".selfcap_experience.json")
    # Two principles describing the "same" lesson get merged rather than
    # duplicated, mirroring EvolveR's embedding-similarity dedup step.
    DEDUP_SIMILARITY_THRESHOLD = 0.72

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path else self.DEFAULT_PATH
        self.trajectories: dict[str, Trajectory] = {}
        self.principles: dict[str, Principle] = {}
        self._index = TextIndex()
        self._load()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def _load(self) -> None:
        if not self.path.exists():
            return
        data = json.loads(self.path.read_text())
        for tid, info in data.get("trajectories", {}).items():
            self.trajectories[tid] = Trajectory(**info)
        for pid, info in data.get("principles", {}).items():
            self.principles[pid] = Principle(**info)
        for pid, p in self.principles.items():
            self._index.upsert(pid, p.description)

    def save(self) -> None:
        data = {
            "trajectories": {k: asdict(v) for k, v in self.trajectories.items()},
            "principles": {k: asdict(v) for k, v in self.principles.items()},
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, indent=2))

    # ------------------------------------------------------------------
    # Trajectory lifecycle
    # ------------------------------------------------------------------
    def add_trajectory(
        self, *, task_name: str, code: str, success: bool, reward: float, error: str | None = None
    ) -> Trajectory:
        traj = Trajectory(
            trajectory_id=str(uuid.uuid4())[:8],
            task_name=task_name,
            code=code,
            success=success,
            reward=reward,
            error=error,
        )
        self.trajectories[traj.trajectory_id] = traj
        return traj

    # ------------------------------------------------------------------
    # Principle lifecycle (reflection / distillation)
    # ------------------------------------------------------------------
    def add_or_merge_principle(
        self,
        *,
        description: str,
        principle_type: PrincipleType,
        task_tags: list[str],
        trajectory_id: str,
        related_skills: list[str] | None = None,
        success: bool,
    ) -> Principle:
        """Add a new principle, or merge into an existing semantically-similar one.

        Mirrors EvolveR's ``ExperienceManager.reflection`` dedup: if a new
        candidate principle is highly similar (by text) to an existing one
        of the same type, we merge (bump usage/success counters, append the
        trajectory id) instead of creating a duplicate.
        """
        best_match: tuple[str, float] | None = None
        for pid, existing in self.principles.items():
            if existing.type != principle_type:
                continue
            sim = self._index.similarity(description, existing.description)
            if best_match is None or sim > best_match[1]:
                best_match = (pid, sim)

        if best_match is not None and best_match[1] >= self.DEDUP_SIMILARITY_THRESHOLD:
            pid, _ = best_match
            p = self.principles[pid]
            p.usage_count += 1
            if success:
                p.success_count += 1
            if trajectory_id not in p.trajectory_ids:
                p.trajectory_ids.append(trajectory_id)
            for tag in task_tags:
                if tag not in p.task_tags:
                    p.task_tags.append(tag)
            for sk in related_skills or []:
                if sk not in p.related_skills:
                    p.related_skills.append(sk)
            return p

        p = Principle(
            principle_id=str(uuid.uuid4())[:8],
            type=principle_type,
            description=description,
            task_tags=list(task_tags),
            related_skills=list(related_skills or []),
            usage_count=1,
            success_count=1 if success else 0,
            trajectory_ids=[trajectory_id],
        )
        self.principles[p.principle_id] = p
        self._index.upsert(p.principle_id, p.description)
        return p

    def record_retrieval_outcome(self, principle_ids: list[str], *, success: bool) -> None:
        """Update usage/success counts for principles that were retrieved
        and actually used in a subsequent (now-scored) rollout."""
        for pid in principle_ids:
            p = self.principles.get(pid)
            if p is None:
                continue
            p.usage_count += 1
            if success:
                p.success_count += 1

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------
    def retrieve(self, query_text: str, *, top_k: int = 4) -> list[Principle]:
        """Return principles ranked by ``similarity * metric_score``.

        Combining text similarity with the EvolveR-style Laplace-smoothed
        success rate means principles that are both relevant *and*
        historically reliable are preferred -- unreliable or rarely-useful
        principles decay out of the top-k even if superficially similar.
        """
        hits = self._index.query(query_text, top_k=top_k * 3)
        scored = [
            (pid, sim * self.principles[pid].metric_score)
            for pid, sim in hits
            if pid in self.principles
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return [self.principles[pid] for pid, _ in scored[:top_k]]

    def get_context_text(self, query_text: str, *, top_k: int = 4) -> tuple[str, list[str]]:
        """Return (formatted guidance text, principle_ids used) for a prompt."""
        principles = self.retrieve(query_text, top_k=top_k)
        if not principles:
            return "", []
        lines = ["# Experience (from past attempts on similar tasks)"]
        for p in principles:
            tag = "TIP" if p.type == "guiding" else "CAUTION"
            lines.append(f"- [{tag}] {p.description} (reliability={p.metric_score:.2f})")
        return "\n".join(lines), [p.principle_id for p in principles]

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------
    def summary(self) -> str:
        guiding = sum(1 for p in self.principles.values() if p.type == "guiding")
        cautionary = sum(1 for p in self.principles.values() if p.type == "cautionary")
        return (
            f"Experience: {len(self.trajectories)} trajectories, "
            f"{len(self.principles)} principles ({guiding} guiding, {cautionary} cautionary)"
        )


__all__ = ["ExperienceManager", "Principle", "Trajectory"]
