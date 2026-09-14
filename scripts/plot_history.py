"""Render a self-improvement curve (success rate per round, per task) and a
skill-library-growth curve from a ``run_training.py`` ``history.json``.

Usage::

    .venv/bin/python scripts/plot_history.py --run-name real_run1
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tyro

from benchmark.tasks import get_task


@dataclass
class Args:
    run_name: str = "real_run1"
    out: str | None = None


def main(args: Args) -> None:
    runs_root = Path(__file__).resolve().parent.parent / "runs"
    history_path = runs_root / args.run_name / "history.json"
    data = json.loads(history_path.read_text())
    # Verification trials (skill-promotion re-runs) and validation trials
    # (frozen held-out eval, round_idx=-1) aren't part of the training curve.
    trials = [t for t in data["trials"] if not t.get("is_verification") and not t.get("is_validation")]

    by_task_round: dict[str, dict[int, list[bool]]] = defaultdict(lambda: defaultdict(list))
    # Skills are tracked per (platform, skill_group) library, not per task
    # name -- several task names commonly share one skill_group (e.g. all
    # four cube-manipulation tasks do by default), so "library growth" must
    # dedupe by the resolved skill_group key before summing, or a shared
    # library's skill count would get counted once per task name that
    # happens to read from it.
    latest_skills_by_group: dict[str, int] = {}
    skills_by_round: dict[int, int] = {}
    for t in sorted(trials, key=lambda t: t["round_idx"]):
        by_task_round[t["task_name"]][t["round_idx"]].append(t["success"])
        group = get_task(t["task_name"]).skill_key()
        latest_skills_by_group[group] = t["skills_available"]
        skills_by_round[t["round_idx"]] = sum(latest_skills_by_group.values())

    tasks = sorted(by_task_round)
    rounds = sorted({t["round_idx"] for t in trials})

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    ax = axes[0]
    for task in tasks:
        ys = [
            (sum(by_task_round[task].get(r, [])) / len(by_task_round[task][r])) if by_task_round[task].get(r) else None
            for r in rounds
        ]
        xs = [r for r, y in zip(rounds, ys) if y is not None]
        ys = [y for y in ys if y is not None]
        ax.plot(xs, ys, marker="o", label=task)
    ax.set_xlabel("round")
    ax.set_ylabel("success rate")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title(f"EvoCAP self-improvement ({data['config']['model']})")
    ax.legend()
    ax.grid(alpha=0.3)

    ax2 = axes[1]
    xs = sorted(skills_by_round)
    ys = [skills_by_round[r] for r in xs]
    ax2.plot(xs, ys, marker="s", color="tab:green")
    ax2.set_xlabel("round")
    ax2.set_ylabel("# usable skills in library")
    ax2.set_title("Skill library growth")
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    out_path = Path(args.out) if args.out else runs_root / args.run_name / "self_improvement.png"
    fig.savefig(out_path, dpi=150)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main(tyro.cli(Args))
