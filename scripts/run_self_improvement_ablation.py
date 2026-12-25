"""Before/after self-improvement ablation.

Compares two `SelfCapOrchestrator` instances on the *same* held-out
iterations/seeds (disjoint from ``run_basic_experiment.py``'s training
seeds, so this is an actual held-out evaluation, not a replay):

  - **baseline** ("before self-improvement"): a cold-start orchestrator
    with an empty `SkillLibrary` and `ExperienceManager` -- i.e. what the
    ExecutorAgent produces with *no* accumulated skills/experience at all.
  - **improved** ("after self-improvement"): an orchestrator whose
    `SkillLibrary`/`ExperienceManager` are seeded from a *copy* of the
    artifacts a prior `run_basic_experiment.py` run already produced
    (``runs/basic_experiment/{skills,experience}.json`` by default).

Both are then run for the same number of iterations over the same task set,
and their first-attempt success rates are compared. This isolates the
effect of *transferring* previously-distilled skills/experience to new
episodes, separate from within-run learning (both groups can still keep
learning/debugging during this evaluation; the point is where each one
*starts* and how it trends).

Usage:

    python scripts/run_basic_experiment.py             # produces the trained artifacts first
    python scripts/run_self_improvement_ablation.py    # then compare cold vs warm start
"""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import tyro

from selfcap.agents.base import AgentModelConfig
from selfcap.agents.orchestrator import SelfCapOrchestrator, TrialRecord


@dataclass
class Args:
    tasks: list[str] = field(default_factory=lambda: ["cube_lift", "cube_stack", "cube_restack"])
    held_out_iterations: int = 15
    # Disjoint from run_basic_experiment.py's default seeds (0..iterations-1)
    # so this is a genuine held-out eval, not a replay of training seeds.
    seed_offset: int = 100
    max_debug_attempts: int = 2
    model: str = os.environ.get("SELFCAP_MODEL", "mock")
    trained_skills: str = "runs/basic_experiment/skills.json"
    trained_experience: str = "runs/basic_experiment/experience.json"
    output_dir: str = "runs/ablation"


def _group_summary(records: list[TrialRecord]) -> dict:
    n = len(records)
    n_success = sum(r.success for r in records)
    n_first_try = sum(r.first_attempt_success for r in records)
    return {
        "n_trials": n,
        "success_rate": n_success / n if n else 0.0,
        "first_attempt_success_rate": n_first_try / n if n else 0.0,
        "mean_attempts": sum(r.num_attempts for r in records) / n if n else 0.0,
    }


def run_group(
    *,
    label: str,
    tasks: list[str],
    iterations: int,
    seed_offset: int,
    max_debug_attempts: int,
    model: str,
    skill_library_path: Path,
    experience_path: Path,
    output_dir: Path,
) -> SelfCapOrchestrator:
    print(f"\n=== Running group: {label} ===")
    orchestrator = SelfCapOrchestrator(
        model_config=AgentModelConfig(model=model),
        skill_library_path=skill_library_path,
        experience_path=experience_path,
        max_debug_attempts=max_debug_attempts,
    )
    orchestrator.run(
        task_names=tasks,
        iterations=iterations,
        seed_offset=seed_offset,
        output_dir=output_dir / label,
    )
    return orchestrator


def main(args: Args) -> None:
    output_dir = Path(args.output_dir)
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # "before": cold start, empty skill/experience files (just don't create them).
    baseline_skills = output_dir / "baseline_skills.json"
    baseline_experience = output_dir / "baseline_experience.json"

    # "after": warm start, seeded from a *copy* of the already-trained
    # artifacts so this run doesn't mutate the originals.
    improved_skills = output_dir / "improved_skills.json"
    improved_experience = output_dir / "improved_experience.json"
    trained_skills_path = Path(args.trained_skills)
    trained_experience_path = Path(args.trained_experience)
    if not trained_skills_path.exists() or not trained_experience_path.exists():
        raise FileNotFoundError(
            f"Trained artifacts not found at {trained_skills_path} / {trained_experience_path}. "
            "Run `python scripts/run_basic_experiment.py` first."
        )
    shutil.copy(trained_skills_path, improved_skills)
    shutil.copy(trained_experience_path, improved_experience)

    baseline = run_group(
        label="baseline_cold_start",
        tasks=args.tasks,
        iterations=args.held_out_iterations,
        seed_offset=args.seed_offset,
        max_debug_attempts=args.max_debug_attempts,
        model=args.model,
        skill_library_path=baseline_skills,
        experience_path=baseline_experience,
        output_dir=output_dir,
    )
    improved = run_group(
        label="improved_warm_start",
        tasks=args.tasks,
        iterations=args.held_out_iterations,
        seed_offset=args.seed_offset,
        max_debug_attempts=args.max_debug_attempts,
        model=args.model,
        skill_library_path=improved_skills,
        experience_path=improved_experience,
        output_dir=output_dir,
    )

    comparison = {"tasks": {}, "overall": {}}
    for task in args.tasks:
        b = [r for r in baseline.records if r.task_name == task]
        i = [r for r in improved.records if r.task_name == task]
        comparison["tasks"][task] = {"baseline_cold_start": _group_summary(b), "improved_warm_start": _group_summary(i)}
    comparison["overall"] = {
        "baseline_cold_start": _group_summary(baseline.records),
        "improved_warm_start": _group_summary(improved.records),
    }
    comparison["per_iteration"] = {
        "baseline_cold_start": [
            {"iteration": r.iteration, "task_name": r.task_name, "first_attempt_success": r.first_attempt_success, "success": r.success}
            for r in baseline.records
        ],
        "improved_warm_start": [
            {"iteration": r.iteration, "task_name": r.task_name, "first_attempt_success": r.first_attempt_success, "success": r.success}
            for r in improved.records
        ],
    }
    (output_dir / "comparison.json").write_text(json.dumps(comparison, indent=2))

    print("\n=== Before vs after self-improvement (held-out eval) ===")
    for task in args.tasks:
        b = comparison["tasks"][task]["baseline_cold_start"]
        i = comparison["tasks"][task]["improved_warm_start"]
        print(
            f"{task:12s} first-attempt success: "
            f"baseline(cold)={b['first_attempt_success_rate']:.2f}  "
            f"improved(warm)={i['first_attempt_success_rate']:.2f}  "
            f"(delta={i['first_attempt_success_rate'] - b['first_attempt_success_rate']:+.2f})"
        )
    b_all = comparison["overall"]["baseline_cold_start"]
    i_all = comparison["overall"]["improved_warm_start"]
    print(
        f"{'OVERALL':12s} first-attempt success: "
        f"baseline(cold)={b_all['first_attempt_success_rate']:.2f}  "
        f"improved(warm)={i_all['first_attempt_success_rate']:.2f}  "
        f"(delta={i_all['first_attempt_success_rate'] - b_all['first_attempt_success_rate']:+.2f})"
    )
    print(f"\nFull comparison written to {output_dir / 'comparison.json'}")


if __name__ == "__main__":
    main(tyro.cli(Args))
