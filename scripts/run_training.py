"""CLI entry point for an EvoCAP self-improvement training run.

Usage::

    .venv/bin/python scripts/run_training.py --run-name real_run1 \\
        --tasks cube_lift cube_stack cube_restack cube_tower \\
        --num-rounds 5 --verify-every 2 --val-seeds-per-task 3

Set ``EVOCAP_MODEL=mock`` in the environment to use the offline mock LLM
instead of the real ARK ``glm-5.2`` endpoint.

Note: skills persist at the repo-level ``evocap/skills/<platform>/<task>/``
(see ``evocap.skills.library.default_skill_root``), *not* under
``runs/<run-name>/``, so they accumulate across training runs by default --
only ``trajectories.json``/``history.json``/``videos/`` are run-scoped.
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
# Only takes effect for LIBERO-PRO tasks/venv (harmless otherwise: nothing
# in the Robosuite path reads this var) -- without it, ``import libero``
# hits an interactive "Do you want to specify a custom path...?" prompt the
# first time ``~/.libero/config.yaml`` doesn't exist, which hangs/EOFErrors
# in a non-interactive run. Reuses cap-x's own checked-out LIBERO-PRO
# config/assets directly (absolute path, no evocap-local copy -- same
# reuse-not-duplicate convention as evocap's main venv pointing its
# Robosuite install at cap-x's ``capx/third_party/robosuite``) rather than
# writing to the shared ``~/.libero`` default.
os.environ.setdefault(
    "LIBERO_CONFIG_PATH",
    str(Path(__file__).resolve().parent.parent.parent / "cap-x" / ".libero"),
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import tyro  # noqa: E402

from benchmark.mock_fixtures import build_mock_llm_client  # noqa: E402
from benchmark.tasks import get_task  # noqa: E402
from benchmark.tool_registry import build_tool_registry  # noqa: E402
from evocap.agents.orchestrator import SelfImprovementLoop  # noqa: E402
from evocap.llm.config import LLMConfig  # noqa: E402
from evocap.llm.router import LLMRouter  # noqa: E402


@dataclass
class Args:
    run_name: str = "run1"
    """Subdirectory of runs/ to write skills/experience/history to."""

    tasks: tuple[str, ...] = ("cube_lift", "cube_stack", "cube_restack", "cube_tower")

    num_rounds: int = 5
    trials_per_task_per_round: int = 1
    verify_every: int = 2
    verify_num_trials: int = 2
    max_debug_attempts: int = 2
    sandbox_timeout_s: float = 240.0
    seed_offset: int = 0

    fresh: bool = False
    """If True, wipe any existing run directory with this name before starting."""

    record_video: bool = False
    """If True, also render + save an MP4 of each trial's episode under runs/<name>/videos/."""

    record_verification_video: bool = False
    """If True (and --record-video), also save video for the periodic skill-verification trials."""

    val_seeds_per_task: int = 0
    """If >0, after training run a frozen validation pass on this many held-out seeds
    per task (skill library + principles untouched) and report train-vs-val
    success rates."""

    val_seed_offset: int = 500_000
    """Seed range for the validation pass; kept far from any training seed range."""


def main(args: Args) -> None:
    runs_root = Path(__file__).resolve().parent.parent / "runs"
    run_dir = runs_root / args.run_name
    if args.fresh and run_dir.exists():
        import shutil

        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    config = LLMConfig()
    llm = build_mock_llm_client() if config.is_mock else LLMRouter(config)
    print(f"[run_training] model={config.model} is_mock={config.is_mock} run_dir={run_dir}")

    loop = SelfImprovementLoop(
        llm,
        run_dir,
        task_lookup=get_task,
        tool_registry_factory=build_tool_registry,
        max_debug_attempts=args.max_debug_attempts,
        sandbox_timeout_s=args.sandbox_timeout_s,
        verify_num_trials=args.verify_num_trials,
        record_video=args.record_video,
        record_verification_video=args.record_verification_video,
    )
    if args.record_video:
        print(f"[run_training] recording videos to {loop.video_dir}")

    def on_trial(round_idx, task, traj):
        video_note = ""
        if loop.history.trials and loop.history.trials[-1].video_path:
            video_note = f" video={loop.history.trials[-1].video_path}"
        print(
            f"[TRIAL] round={round_idx} task={task.name} seed={traj.seed} "
            f"success={traj.success} attempts={traj.num_attempts} reward={traj.reward:.3f} "
            f"skills={len(loop.skills_for(task).usable_skills())}{video_note}",
            flush=True,
        )

    start = time.time()
    history = loop.run_loop(
        list(args.tasks),
        num_rounds=args.num_rounds,
        trials_per_task_per_round=args.trials_per_task_per_round,
        verify_every=args.verify_every,
        seed_offset=args.seed_offset,
        on_trial=on_trial,
    )
    elapsed = time.time() - start

    val_rates: dict[str, float] | None = None
    if args.val_seeds_per_task > 0:
        print(f"\n[run_training] running frozen validation pass ({args.val_seeds_per_task} seeds/task)...")

        def on_val_trial(task, traj):
            print(
                f"[VAL] task={task.name} seed={traj.seed} success={traj.success} "
                f"attempts={traj.num_attempts} reward={traj.reward:.3f}",
                flush=True,
            )

        val_rates = loop.run_validation(
            list(args.tasks),
            num_seeds_per_task=args.val_seeds_per_task,
            seed_offset=args.val_seed_offset,
            on_trial=on_val_trial,
        )

    out = {
        "config": {
            "model": config.model,
            "tasks": list(args.tasks),
            "num_rounds": args.num_rounds,
            "trials_per_task_per_round": args.trials_per_task_per_round,
            "verify_every": args.verify_every,
            "verify_num_trials": args.verify_num_trials,
            "val_seeds_per_task": args.val_seeds_per_task,
            "elapsed_s": elapsed,
        },
        "trials": [asdict(t) for t in history.trials],
        "verifications": [asdict(v) for v in history.verifications],
        "validation": val_rates,
    }
    out_path = run_dir / "history.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n[run_training] done in {elapsed:.1f}s. History written to {out_path}")
    print(loop.skills_summary())
    print(loop.trajectories.summary())
    if val_rates is not None:
        train_rates: dict[str, list[bool]] = {}
        for t in history.trials:
            if not t.is_verification and not t.is_validation:
                train_rates.setdefault(t.task_name, []).append(t.success)
        print("\n=== Train vs frozen-validation success rate ===")
        for name in args.tasks:
            tr = train_rates.get(name, [])
            tr_rate = sum(tr) / len(tr) if tr else float("nan")
            print(f"  {name:14s} train={tr_rate:.2f} ({len(tr)} trials)  val={val_rates.get(name, float('nan')):.2f} ({args.val_seeds_per_task} trials)")
        print(f"  {'overall':14s} val={val_rates['overall']:.2f}")


if __name__ == "__main__":
    main(tyro.cli(Args))
