#!/usr/bin/env python3
"""Aggregate CaP-X benchmark results into a single report.

Scans the ``outputs/`` directory for ``summaries.txt`` files produced by
``secap.envs.launch`` and compiles them into:

1. **benchmark_report.txt** — human-readable formatted report with per-benchmark
   and overall success rates.
2. **benchmark_summary.csv** — machine-readable CSV for easy plotting/comparison.

Directory structure expected (produced by launch.py / run_batch.py / run_libero_batch.py)::

    outputs/
        <model_name>/
            <experiment_name>/
                summaries.txt          ← parsed by this script
                trial_01_sandboxrc_0_reward_1.0_taskcompleted_1/
                ...
        libero_batch_run/
            <suite_name>/
                <task_name>/
                    <model_name>/
                        run/
                            summaries.txt
                            trial_*/
        b1k_<activity>/
            <model_name>/
                <activity>/
                    summaries.txt   (or similar nested structure)

Usage::

    python scripts/aggregate_results.py [--output-dir ./outputs] [--model MODEL]

    # Only aggregate a specific model's results
    python scripts/aggregate_results.py --output-dir ./outputs --model google/gemini-3.1-pro-preview
"""

from __future__ import annotations

import csv
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import tyro


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class ExperimentResult:
    """Parsed result of a single experiment (one summaries.txt file)."""

    benchmark: str          # "Robosuite", "LIBERO-PRO", "BEHAVIOR", or "Unknown"
    model: str
    config_path: str
    git_commit: str
    dirty: bool
    total_trials: int
    success_rate: float          # code generation success rate
    average_reward: float
    task_completed_count: int   # number of successful task completions
    average_code_blocks: float
    average_regenerations: float
    average_finishes: float
    elapsed_time: float
    summaries_path: Path
    experiment_name: str = ""   # derived from path


@dataclass
class Args:
    """Command-line arguments for result aggregation."""

    output_dir: Path = Path("outputs")
    """Root output directory to scan for results."""

    model: str | None = None
    """Filter results to a specific model name (substring match)."""

    report_path: Path | None = None
    """Path for the text report (default: <output_dir>/benchmark_report.txt)."""

    csv_path: Path | None = None
    """Path for the CSV summary (default: <output_dir>/benchmark_summary.csv)."""

    verbose: bool = False
    """Print each parsed experiment as it's found."""


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

# Regex patterns for summaries.txt fields
_PATTERNS = {
    "model":               re.compile(r"^Model:\s*(.+)$", re.MULTILINE),
    "config_path":         re.compile(r"^Config Path:\s*(.+)$", re.MULTILINE),
    "git_commit":          re.compile(r"^Git Commit:\s*(\S+)\s*\(Dirty:\s*(True|False)\)", re.MULTILINE),
    "total_trials":        re.compile(r"^Total number of trials:\s*(\d+)", re.MULTILINE),
    "success_metrics":     re.compile(
        r"Code generation success rate / Average reward / Task completed:\s*\n"
        r"([\d.]+)/([\d.]+)/(\d+)", re.MULTILINE
    ),
    "avg_code_blocks":     re.compile(r"^Average code blocks:\s*([\d.]+)", re.MULTILINE),
    "avg_regenerations":   re.compile(r"^Average regenerations:\s*([\d.]+)", re.MULTILINE),
    "avg_finishes":        re.compile(r"^Average finishes:\s*([\d.]+)", re.MULTILINE),
    "elapsed_time":        re.compile(r"^Elapsed time:\s*([\d.]+)", re.MULTILINE),
}

# Heuristics for benchmark classification
def _classify_benchmark(path: Path) -> str:
    """Classify an experiment path into a benchmark category."""
    path_str = str(path).lower()
    if "libero" in path_str:
        return "LIBERO-PRO"
    if "b1k" in path_str or "behavior" in path_str or "r1pro" in path_str:
        return "BEHAVIOR"
    if "robosuite" in path_str or "franka" in path_str or "cube" in path_str or \
       "nut_assembly" in path_str or "spill_wipe" in path_str or "two_arm" in path_str or \
       "handover" in path_str:
        return "Robosuite"
    return "Unknown"


def _parse_summaries(summaries_path: Path) -> ExperimentResult | None:
    """Parse a single summaries.txt file into an ExperimentResult.

    Returns None if the file doesn't contain recognizable metrics.
    """
    try:
        text = summaries_path.read_text()
    except Exception as e:
        print(f"  WARNING: Could not read {summaries_path}: {e}", file=sys.stderr)
        return None

    # Extract fields
    model_match = _PATTERNS["model"].search(text)
    config_match = _PATTERNS["config_path"].search(text)
    git_match = _PATTERNS["git_commit"].search(text)
    trials_match = _PATTERNS["total_trials"].search(text)
    metrics_match = _PATTERNS["success_metrics"].search(text)
    code_blocks_match = _PATTERNS["avg_code_blocks"].search(text)
    regen_match = _PATTERNS["avg_regenerations"].search(text)
    finishes_match = _PATTERNS["avg_finishes"].search(text)
    elapsed_match = _PATTERNS["elapsed_time"].search(text)

    # Require at least the core metrics line
    if not metrics_match or not trials_match:
        return None

    model = model_match.group(1).strip() if model_match else "unknown"
    config_path = config_match.group(1).strip() if config_match else "unknown"
    git_commit = git_match.group(1) if git_match else "unknown"
    dirty = (git_match.group(2) == "True") if git_match else False

    experiment_name = summaries_path.parent.name
    # For LIBERO batch: experiment_name is "run", parent.parent is model, parent.parent.parent is task
    # Try to get a more meaningful name
    parts = summaries_path.parent.parts
    if "run" in parts:
        # LIBERO batch structure: .../suite/task/model/run
        idx = parts.index("run")
        if idx >= 2:
            experiment_name = f"{parts[idx-2]}/{parts[idx-1]}"
        elif idx >= 1:
            experiment_name = parts[idx-1]

    return ExperimentResult(
        benchmark=_classify_benchmark(summaries_path),
        model=model,
        config_path=config_path,
        git_commit=git_commit,
        dirty=dirty,
        total_trials=int(trials_match.group(1)),
        success_rate=float(metrics_match.group(1)),
        average_reward=float(metrics_match.group(2)),
        task_completed_count=int(metrics_match.group(3)),
        average_code_blocks=float(code_blocks_match.group(1)) if code_blocks_match else 0.0,
        average_regenerations=float(regen_match.group(1)) if regen_match else 0.0,
        average_finishes=float(finishes_match.group(1)) if finishes_match else 0.0,
        elapsed_time=float(elapsed_match.group(1)) if elapsed_match else 0.0,
        summaries_path=summaries_path,
        experiment_name=experiment_name,
    )


def find_all_results(output_dir: Path, model_filter: str | None = None) -> list[ExperimentResult]:
    """Recursively scan output_dir for all summaries.txt files."""
    results: list[ExperimentResult] = []
    for summaries_path in output_dir.rglob("summaries.txt"):
        result = _parse_summaries(summaries_path)
        if result is None:
            continue
        if model_filter and model_filter.lower() not in result.model.lower():
            continue
        results.append(result)
    # Sort: benchmark → model → experiment_name
    results.sort(key=lambda r: (r.benchmark, r.model, r.experiment_name))
    return results


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------

def _task_success_rate(result: ExperimentResult) -> float:
    """Compute task success rate = task_completed_count / total_trials."""
    if result.total_trials == 0:
        return 0.0
    return result.task_completed_count / result.total_trials


def generate_report(results: list[ExperimentResult], output_dir: Path) -> str:
    """Generate a human-readable text report."""
    lines: list[str] = []
    lines.append("=" * 80)
    lines.append("CaP-X Benchmark Results Report")
    lines.append("=" * 80)
    lines.append("")

    if not results:
        lines.append("No results found. Run benchmarks first.")
        return "\n".join(lines)

    # Group by benchmark
    benchmarks: dict[str, list[ExperimentResult]] = {}
    for r in results:
        benchmarks.setdefault(r.benchmark, []).append(r)

    # Overall summary table
    lines.append("── Overall Summary ──")
    lines.append("")
    header = f"{'Benchmark':<14} {'Experiments':>11} {'Total Trials':>13} {'Avg Task Succ':>14} {'Avg Reward':>11}"
    lines.append(header)
    lines.append("-" * len(header))

    all_trials = 0
    all_successes = 0

    for bench_name in ["Robosuite", "LIBERO-PRO", "BEHAVIOR", "Unknown"]:
        bench_results = benchmarks.get(bench_name, [])
        if not bench_results:
            continue

        total_t = sum(r.total_trials for r in bench_results)
        total_s = sum(r.task_completed_count for r in bench_results)
        avg_succ = (total_s / total_t * 100) if total_t > 0 else 0.0
        avg_reward = sum(r.average_reward for r in bench_results) / len(bench_results)

        lines.append(
            f"{bench_name:<14} {len(bench_results):>11} {total_t:>13} "
            f"{avg_succ:>13.1f}% {avg_reward:>11.3f}"
        )
        all_trials += total_t
        all_successes += total_s

    lines.append("-" * len(header))
    overall_succ = (all_successes / all_trials * 100) if all_trials > 0 else 0.0
    lines.append(
        f"{'TOTAL':<14} {len(results):>11} {all_trials:>13} "
        f"{overall_succ:>13.1f}% {'':>11}"
    )
    lines.append("")

    # Per-benchmark detail
    for bench_name in ["Robosuite", "LIBERO-PRO", "BEHAVIOR", "Unknown"]:
        bench_results = benchmarks.get(bench_name, [])
        if not bench_results:
            continue

        lines.append("")
        lines.append("═" * 80)
        lines.append(f"  {bench_name} — Detailed Results")
        lines.append("═" * 80)
        lines.append("")

        # Group by model within benchmark
        by_model: dict[str, list[ExperimentResult]] = {}
        for r in bench_results:
            by_model.setdefault(r.model, []).append(r)

        for model, model_results in by_model.items():
            lines.append(f"  Model: {model}")
            lines.append(f"  {'─' * 76}")

            detail_header = (
                f"  {'Experiment':<40} {'Trials':>6} {'TaskSucc':>8} "
                f"{'Reward':>7} {'CodeSucc':>9} {'Time(s)':>8}"
            )
            lines.append(detail_header)
            lines.append(f"  {'-' * 76}")

            for r in model_results:
                task_succ = _task_success_rate(r) * 100
                lines.append(
                    f"  {r.experiment_name:<40} {r.total_trials:>6} "
                    f"{task_succ:>7.1f}% {r.average_reward:>7.3f} "
                    f"{r.success_rate:>8.1f}% {r.elapsed_time:>8.0f}"
                )

            # Model-level summary
            m_trials = sum(r.total_trials for r in model_results)
            m_successes = sum(r.task_completed_count for r in model_results)
            m_succ = (m_successes / m_trials * 100) if m_trials > 0 else 0.0
            m_reward = sum(r.average_reward for r in model_results) / len(model_results)
            m_time = sum(r.elapsed_time for r in model_results)
            lines.append(f"  {'-' * 76}")
            lines.append(
                f"  {'[Model Average]':<40} {m_trials:>6} "
                f"{m_succ:>7.1f}% {m_reward:>7.3f} "
                f"{'':>9} {m_time:>8.0f}"
            )
            lines.append("")

    # Footer with metadata
    lines.append("")
    lines.append("=" * 80)
    lines.append("Metadata:")
    sample = results[0]
    lines.append(f"  Git commit: {sample.git_commit} (Dirty: {sample.dirty})")
    lines.append(f"  Total experiments: {len(results)}")
    lines.append(f"  Total trials: {all_trials}")
    lines.append(f"  Overall task success rate: {overall_succ:.1f}%")
    lines.append("=" * 80)

    return "\n".join(lines)


def generate_csv(results: list[ExperimentResult], output_path: Path) -> None:
    """Write results to a CSV file."""
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "benchmark", "model", "experiment", "config_path",
            "total_trials", "task_completed_count", "task_success_rate",
            "code_gen_success_rate", "average_reward",
            "avg_code_blocks", "avg_regenerations", "avg_finishes",
            "elapsed_time_s", "git_commit", "dirty",
        ])
        for r in results:
            writer.writerow([
                r.benchmark, r.model, r.experiment_name, r.config_path,
                r.total_trials, r.task_completed_count,
                f"{_task_success_rate(r):.4f}",
                f"{r.success_rate:.4f}", f"{r.average_reward:.4f}",
                f"{r.average_code_blocks:.4f}", f"{r.average_regenerations:.4f}",
                f"{r.average_finishes:.4f}", f"{r.elapsed_time:.2f}",
                r.git_commit, r.dirty,
            ])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args: Args) -> None:
    print(f"Scanning {args.output_dir} for results...")
    results = find_all_results(args.output_dir, args.model)

    if not results:
        print("No results found. Make sure benchmarks have been run and outputs/ contains summaries.txt files.")
        sys.exit(1)

    print(f"Found {len(results)} experiment result(s):")
    if args.verbose:
        for r in results:
            task_succ = _task_success_rate(r) * 100
            print(f"  [{r.benchmark}] {r.model}/{r.experiment_name}: "
                  f"{r.task_completed_count}/{r.total_trials} = {task_succ:.1f}%")

    # Generate text report
    report = generate_report(results, args.output_dir)
    report_path = args.report_path or (args.output_dir / "benchmark_report.txt")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report)
    print(f"\nReport saved to: {report_path}")

    # Generate CSV
    csv_path = args.csv_path or (args.output_dir / "benchmark_summary.csv")
    generate_csv(results, csv_path)
    print(f"CSV saved to: {csv_path}")

    # Also print report to console
    print()
    print(report)


if __name__ == "__main__":
    tyro.cli(main)
