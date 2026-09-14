"""``TrajectoryStore``: persistent history of every trial's :class:`Trajectory`
(code, success/reward/error, structured events, ...) -- the raw material
:mod:`evocap.experience.analysis`'s offline batch clustering mines for
macro-level patterns.

Real-time, per-trial principle distillation (guiding/cautionary natural-
language lessons) is no longer a separate subsystem: it lives on
:class:`~evocap.skills.library.SkillLibrary` as TEXT-kind
:class:`~evocap.core.types.SkillRecord`\\ s (``upsert_principle``/
``retrieve_principles``/``record_principle_outcome``), sharing one store,
one persistence format, and one credit-assignment mechanism with CODE-kind
skills instead of a second, parallel one. This store is trajectory-history
only.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path

from evocap.core.interfaces import TrajectoryStoreInterface
from evocap.core.types import LogEvent, Trajectory


class TrajectoryStore(TrajectoryStoreInterface):
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.trajectories: dict[str, Trajectory] = {}
        self._load()

    # ------------------------------------------------------------------
    def _load(self) -> None:
        if not self.path.exists():
            return
        data = json.loads(self.path.read_text())
        for tid, info in data.get("trajectories", {}).items():
            events = [LogEvent(tag=e["tag"], fields=e["fields"], t=e.get("t", 0.0)) for e in info.get("events", [])]
            self.trajectories[tid] = Trajectory(
                trajectory_id=tid,
                task_name=info["task_name"],
                seed=info["seed"],
                code=info["code"],
                success=info["success"],
                reward=info["reward"],
                error=info.get("error"),
                events=events,
                num_attempts=info.get("num_attempts", 1),
                skills_used=info.get("skills_used", []),
                tools_used=info.get("tools_used", []),
                created_at=info.get("created_at", 0.0),
            )

    def save(self) -> None:
        data = {
            "trajectories": {
                tid: {
                    "task_name": t.task_name,
                    "seed": t.seed,
                    "code": t.code,
                    "success": t.success,
                    "reward": t.reward,
                    "error": t.error,
                    "events": [{"tag": e.tag, "fields": e.fields, "t": e.t} for e in t.events],
                    "num_attempts": t.num_attempts,
                    "skills_used": t.skills_used,
                    "tools_used": t.tools_used,
                    "created_at": t.created_at,
                }
                for tid, t in self.trajectories.items()
            }
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, indent=2))

    # ------------------------------------------------------------------
    def new_trajectory(
        self,
        *,
        task_name: str,
        seed: int,
        code: str,
        success: bool,
        reward: float,
        error: str | None,
        events: list[LogEvent] | None = None,
        num_attempts: int = 1,
        skills_used: list[str] | None = None,
        tools_used: list[str] | None = None,
    ) -> Trajectory:
        traj = Trajectory(
            trajectory_id=f"traj_{uuid.uuid4().hex[:12]}",
            task_name=task_name,
            seed=seed,
            code=code,
            success=success,
            reward=reward,
            error=error,
            events=events or [],
            num_attempts=num_attempts,
            skills_used=skills_used or [],
            tools_used=tools_used or [],
        )
        self.add_trajectory(traj)
        return traj

    def add_trajectory(self, trajectory: Trajectory) -> None:
        self.trajectories[trajectory.trajectory_id] = trajectory

    def recent_trajectories(self, task_name: str | None = None, limit: int = 200) -> list[Trajectory]:
        items = [t for t in self.trajectories.values() if task_name is None or t.task_name == task_name]
        items.sort(key=lambda t: t.created_at)
        return items[-limit:]

    def summary(self) -> str:
        n_success = sum(1 for t in self.trajectories.values() if t.success)
        return f"Trajectories: {len(self.trajectories)} ({n_success} succeeded)"


__all__ = ["TrajectoryStore"]
