"""Basic experiment: self-improving executor/summarizer loop on three Franka tasks.

Runs :class:`selfcap.agents.orchestrator.SelfCapOrchestrator` for a number of
iterations against ``cube_lift``, ``cube_stack``, and ``cube_restack`` (the three
``robosuite``/Franka tasks this project's lean, privileged-API setup can run
end-to-end -- see ``selfcap/benchmark/tasks.py``), using the offline mock LLM
by default so it needs no network access or API key.

Usage:

    python scripts/run_basic_experiment.py
    python scripts/run_basic_experiment.py --iterations 20 --max-debug-attempts 3
    # with a real OpenAI-compatible model instead of the mock:
    # Set SELFCAP_API_KEY in the environment first.
    python scripts/run_basic_experiment.py --model gpt-4o
"""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import shutil
from dataclasses import dataclass, field
from pathlib import Path

import tyro

from selfcap.agents.base import AgentModelConfig
from selfcap.agents.orchestrator import SelfCapOrchestrator


@dataclass
class Args:
    tasks: list[str] = field(default_factory=lambda: ["cube_lift", "cube_stack", "cube_restack"])
    iterations: int = 20
    max_debug_attempts: int = 2
    min_skill_occurrences: int = 2
    seed_offset: int = 0
    model: str = os.environ.get("SELFCAP_MODEL", "mock")
    output_dir: str = "runs/basic_experiment"
    fresh: bool = True  # wipe any skill-library/experience state from a previous run first


def main(args: Args) -> None:
    output_dir = Path(args.output_dir)
    skill_path = output_dir / "skills.json"
    experience_path = output_dir / "experience.json"
    if args.fresh and output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_config = AgentModelConfig(model=args.model)
    orchestrator = SelfCapOrchestrator(
        model_config=model_config,
        skill_library_path=skill_path,
        experience_path=experience_path,
        max_debug_attempts=args.max_debug_attempts,
        min_skill_occurrences=args.min_skill_occurrences,
    )

    print(f"Running basic experiment: tasks={args.tasks} iterations={args.iterations} model={args.model}")
    orchestrator.run(
        task_names=args.tasks,
        iterations=args.iterations,
        seed_offset=args.seed_offset,
        output_dir=output_dir,
    )

    print()
    print("Per-iteration success (rows=task, cols=iteration):")
    print(orchestrator.summary_table())
    print()
    print(orchestrator.skill_library.summary())
    print()
    print(orchestrator.experience_manager.summary())

    print()
    print(
        "Final success saturates near 100% quickly (SummarizerAgent.debug_fix reliably\n"
        "corrects failures within max_debug_attempts), so it's a poor measure of\n"
        "self-improvement by itself. First-attempt success -- whether the ExecutorAgent's\n"
        "*initial* generation succeeded with no debugging round, the one actually shaped\n"
        "by accumulated skills/experience -- is the more meaningful trend:"
    )
    for task_name in args.tasks:
        records = [r for r in orchestrator.records if r.task_name == task_name]
        n_success = sum(r.success for r in records)
        n_first_try = sum(r.first_attempt_success for r in records)
        first_half = records[: len(records) // 2] or records
        second_half = records[len(records) // 2 :] or records
        rate_first_half = sum(r.first_attempt_success for r in first_half) / len(first_half)
        rate_second_half = sum(r.first_attempt_success for r in second_half) / len(second_half)
        print(
            f"{task_name}: {n_success}/{len(records)} succeeded overall; "
            f"{n_first_try}/{len(records)} succeeded on the first attempt "
            f"(first-half first-attempt rate={rate_first_half:.2f}, second-half={rate_second_half:.2f})"
        )

    print(f"\nFull report written to {output_dir / 'report.json'}")


if __name__ == "__main__":
    main(tyro.cli(Args))
