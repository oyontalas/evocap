"""Batch, post-hoc trajectory analysis.

The per-trial ``SkillLibrary.upsert_principle`` reflection (real-time, one
trajectory at a time) and this module (offline, many trajectories at once)
are deliberately two different code paths: batch analysis sees macro-level
structure a single trial can't. "Math modeling" is kept intentionally simple
and inspectable (counting/clustering by an explicit, human-readable
signature) rather than a black-box embedding cluster, favoring legible,
verifiable analysis:

  - failures are clustered by an *error signature* (exception type + the
    last non-blank stderr line);
  - successes are clustered by their *tool/skill call signature* (the sorted
    set of atomic tools + skills a trajectory's code invoked).

Each cluster above a size threshold is handed to the LLM to turn into a
natural-language hypothesis (a candidate experience principle, or a
candidate new skill for the Evolver to consider), which is what actually
"sees" the pattern -- the clustering just decides what's worth asking about.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field

from evocap.core.interfaces import LLMClient
from evocap.core.types import Trajectory
from evocap.prompts.experience import build_batch_analysis_prompt
from evocap.skills.extractor import called_names_in_snippet

_LAST_STDERR_LINE_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*Error[^\n]*)")


def _error_signature(traj: Trajectory) -> str:
    if not traj.error:
        return "unknown_error"
    m = _LAST_STDERR_LINE_RE.findall(traj.error)
    if m:
        return m[-1].strip()[:120]
    return traj.error.strip().splitlines()[-1][:120] if traj.error.strip() else "unknown_error"


def _call_signature(traj: Trajectory) -> str:
    names = sorted(called_names_in_snippet(traj.code))
    return ",".join(names) if names else "(no calls)"


@dataclass
class Cluster:
    signature: str
    kind: str  # "failure" or "success"
    trajectory_ids: list[str] = field(default_factory=list)
    example_code: str = ""
    example_error: str | None = None

    @property
    def size(self) -> int:
        return len(self.trajectory_ids)


@dataclass
class BatchAnalysisResult:
    task_name: str
    num_trajectories: int
    failure_clusters: list[Cluster]
    success_clusters: list[Cluster]
    hypotheses: list[str]


class TrajectoryAnalyzer:
    """Runs the clustering + LLM-hypothesis step of the batch analysis loop."""

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    def cluster(self, trajectories: list[Trajectory]) -> tuple[list[Cluster], list[Cluster]]:
        failure_groups: dict[str, list[Trajectory]] = defaultdict(list)
        success_groups: dict[str, list[Trajectory]] = defaultdict(list)
        for t in trajectories:
            if t.success:
                success_groups[_call_signature(t)].append(t)
            else:
                failure_groups[_error_signature(t)].append(t)

        failure_clusters = [
            Cluster(
                signature=sig,
                kind="failure",
                trajectory_ids=[t.trajectory_id for t in items],
                example_code=items[0].code,
                example_error=items[0].error,
            )
            for sig, items in failure_groups.items()
        ]
        success_clusters = [
            Cluster(
                signature=sig,
                kind="success",
                trajectory_ids=[t.trajectory_id for t in items],
                example_code=items[0].code,
            )
            for sig, items in success_groups.items()
            if len(items) >= 2  # only recurring success patterns are interesting
        ]
        return failure_clusters, success_clusters

    def analyze(self, task_name: str, trajectories: list[Trajectory]) -> BatchAnalysisResult:
        if not trajectories:
            return BatchAnalysisResult(task_name, 0, [], [], [])
        failure_clusters, success_clusters = self.cluster(trajectories)
        all_clusters = failure_clusters + success_clusters
        if not all_clusters:
            return BatchAnalysisResult(task_name, len(trajectories), [], [], [])
        prompt = build_batch_analysis_prompt(task_name, all_clusters, len(trajectories))
        response = self.llm.complete(prompt, temperature=0.3, max_tokens=1200)
        hypotheses = [
            line.split("HYPOTHESIS:", 1)[1].strip()
            for line in response.splitlines()
            if "HYPOTHESIS:" in line
        ]
        return BatchAnalysisResult(
            task_name=task_name,
            num_trajectories=len(trajectories),
            failure_clusters=failure_clusters,
            success_clusters=success_clusters,
            hypotheses=hypotheses,
        )


__all__ = ["TrajectoryAnalyzer", "BatchAnalysisResult", "Cluster"]
