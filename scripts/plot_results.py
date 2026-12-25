"""Plot the two figures used in the group-meeting report:

1. ``self_improvement_curve.png`` -- first-attempt success rate over the
   course of ``run_basic_experiment.py``'s training loop (rolling window),
   per task.
2. ``ablation_comparison.png`` -- ``run_self_improvement_ablation.py``'s
   held-out "before" (cold-start) vs "after" (warm-start, seeded from the
   trained skill/experience artifacts) comparison: a per-iteration curve
   panel plus an overall bar-chart summary.

Usage:
    python scripts/plot_results.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _rolling_mean(values: list[float], window: int) -> list[float]:
    out = []
    for i in range(len(values)):
        lo = max(0, i - window + 1)
        out.append(sum(values[lo : i + 1]) / (i - lo + 1))
    return out


def plot_training_curve(report_path: Path, output_path: Path, window: int = 5) -> None:
    report = json.loads(report_path.read_text())
    trials = report["trials"]
    tasks = sorted({t["task_name"] for t in trials})

    fig, ax = plt.subplots(figsize=(8, 5))
    for task in tasks:
        rows = sorted((t for t in trials if t["task_name"] == task), key=lambda t: t["iteration"])
        iters = [r["iteration"] for r in rows]
        vals = [1.0 if r["first_attempt_success"] else 0.0 for r in rows]
        smoothed = _rolling_mean(vals, window)
        ax.plot(iters, smoothed, marker="o", markersize=3, label=f"{task} (first-attempt, rolling {window})")

    ax.set_xlabel("Self-improvement iteration")
    ax.set_ylabel("First-attempt success rate")
    ax.set_title("SelfCAP training loop: first-attempt success vs. iteration")
    ax.set_ylim(-0.05, 1.05)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    print(f"Wrote {output_path}")


def plot_ablation_comparison(comparison_path: Path, output_path: Path, window: int = 5) -> None:
    comparison = json.loads(comparison_path.read_text())
    tasks = sorted(comparison["tasks"].keys())

    fig, axes = plt.subplots(1, len(tasks) + 1, figsize=(6 * (len(tasks) + 1), 5))

    for ax, task in zip(axes[: len(tasks)], tasks):
        for label, style in [("baseline_cold_start", "C1"), ("improved_warm_start", "C0")]:
            rows = sorted(
                (r for r in comparison["per_iteration"][label] if r["task_name"] == task),
                key=lambda r: r["iteration"],
            )
            iters = [r["iteration"] for r in rows]
            vals = [1.0 if r["first_attempt_success"] else 0.0 for r in rows]
            smoothed = _rolling_mean(vals, window)
            nice = "after self-improvement (warm start)" if "improved" in label else "before self-improvement (cold start)"
            ax.plot(iters, smoothed, marker="o", markersize=3, color=style, label=nice)
        ax.set_title(f"{task}: held-out first-attempt success")
        ax.set_xlabel("Held-out evaluation iteration")
        ax.set_ylabel("First-attempt success rate (rolling)")
        ax.set_ylim(-0.05, 1.05)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    bar_ax = axes[-1]
    labels = [*tasks, "OVERALL"]
    baseline_vals = [comparison["tasks"][t]["baseline_cold_start"]["first_attempt_success_rate"] for t in tasks]
    baseline_vals.append(comparison["overall"]["baseline_cold_start"]["first_attempt_success_rate"])
    improved_vals = [comparison["tasks"][t]["improved_warm_start"]["first_attempt_success_rate"] for t in tasks]
    improved_vals.append(comparison["overall"]["improved_warm_start"]["first_attempt_success_rate"])

    x = range(len(labels))
    width = 0.35
    bar_ax.bar([i - width / 2 for i in x], baseline_vals, width, label="before (cold start)", color="C1")
    bar_ax.bar([i + width / 2 for i in x], improved_vals, width, label="after (warm start)", color="C0")
    bar_ax.set_xticks(list(x))
    bar_ax.set_xticklabels(labels)
    bar_ax.set_ylabel("First-attempt success rate")
    bar_ax.set_title("Held-out eval: before vs. after self-improvement")
    bar_ax.set_ylim(0, 1.05)
    bar_ax.legend()
    bar_ax.grid(alpha=0.3, axis="y")
    for i, (b, imp) in enumerate(zip(baseline_vals, improved_vals)):
        bar_ax.text(i - width / 2, b + 0.02, f"{b:.2f}", ha="center", fontsize=9)
        bar_ax.text(i + width / 2, imp + 0.02, f"{imp:.2f}", ha="center", fontsize=9)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    print(f"Wrote {output_path}")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    plot_training_curve(
        root / "runs" / "basic_experiment" / "report.json",
        root / "runs" / "basic_experiment" / "self_improvement_curve.png",
    )
    comparison_path = root / "runs" / "ablation" / "comparison.json"
    if comparison_path.exists():
        plot_ablation_comparison(comparison_path, root / "runs" / "ablation" / "ablation_comparison.png")
    else:
        print(f"Skipping ablation plot: {comparison_path} not found yet.")


if __name__ == "__main__":
    main()
