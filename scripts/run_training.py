"""CLI entry point for an EvoCAP self-improvement training run.

Usage::

    .venv/bin/python scripts/run_training.py --run-name real_run1 \\
        --tasks cube_lift cube_stack cube_restack cube_tower \\
        --num-rounds 5 --verify-every 2 --val-seeds-per-task 3

Set ``EVOCAP_MODEL=mock`` in the environment to use the offline mock LLM
instead of the real ARK ``glm-5.2`` endpoint.

By default skills accumulate under ``skills/<platform>/<skill_group>/``.
Use ``--skill-source presets`` for a fresh library under the run directory.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import tyro  # noqa: E402

from benchmark.mock_fixtures import build_mock_llm_client  # noqa: E402
from benchmark.tasks import get_task  # noqa: E402
from benchmark.tool_registry import build_tool_registry  # noqa: E402
from evocap.agents.orchestrator import SelfImprovementLoop  # noqa: E402
from evocap.executor.codeutils import extract_code  # noqa: E402
from evocap.llm.config import LLMConfig  # noqa: E402
from evocap.llm.router import LLMRouter  # noqa: E402
from evocap.paths import run_directory  # noqa: E402
from evocap.prompts.executor import MOTION_GUIDANCE  # noqa: E402


@dataclass
class Args:
    run_name: str = "run1"
    """Subdirectory of logs/runs/ to write trajectories and history to."""

    tasks: tuple[str, ...] = ("cube_lift", "cube_stack", "cube_restack", "cube_tower")

    openrouter_model: str | None = None
    """Use an explicit OpenRouter model and the private provider.yaml in the checkout."""
    service_tier: str | None = None
    """Require this tier in both the provider configuration and the API response."""
    openrouter_reasoning: Literal["low", "medium", "high"] = "low"
    """Reasoning effort for direct OpenRouter requests."""
    skill_source: Literal["shared", "presets"] = "shared"
    """Use the shared skill library or start a run-local library from hand-authored presets."""
    enable_perception: bool = True
    motion_guidance: bool = False
    """Include explicit vertical lift, retreat and pose refresh instructions in the prompt."""
    replay_program: Path | None = None
    """Replay a trusted Python policy on one task with no LLM calls or retries."""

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
    """If True, also render + save an MP4 of each trial's episode under logs/runs/<name>/videos/."""

    record_verification_video: bool = False
    """If True (and --record-video), also save video for the periodic skill-verification trials."""

    val_seeds_per_task: int = 0
    """If >0, after training run a frozen validation pass on this many held-out seeds
    per task (skill library + principles untouched) and report train-vs-val
    success rates."""

    val_seed_offset: int = 500_000
    """Seed range for the validation pass; kept far from any training seed range."""


class FixedProgram:
    """Supply a constant Executor response for frozen-policy evaluation."""

    def __init__(self, path: Path):
        self.code = path.read_text(encoding="utf-8").strip()
        if not self.code or extract_code(self.code) != self.code:
            raise ValueError("Replay requires a non-empty, unfenced Python program")
        compile(self.code, str(path), "exec")
        self.digest = hashlib.sha256(self.code.encode()).hexdigest()

    def complete(self, messages, **kwargs) -> str:
        return self.code


def main(args: Args) -> None:
    run_dir = run_directory(args.run_name)
    if (args.openrouter_model is None) != (args.service_tier is None):
        raise ValueError("Specify --openrouter-model and --service-tier together")
    if args.replay_program is not None:
        if len(args.tasks) != 1 or args.num_rounds or args.val_seeds_per_task < 1 or args.openrouter_model:
            raise ValueError("Replay needs one task, zero training rounds, validation seeds and no model")
        if args.fresh or run_dir.exists():
            raise ValueError("Use a new run name for replay")
        args.max_debug_attempts = 0
        llm = FixedProgram(args.replay_program)
        config = LLMConfig(model="replay", api_key=None)
    elif args.openrouter_model is not None:
        from evocap.llm.openrouter import openrouter_config

        config = openrouter_config(args.openrouter_model, args.service_tier, run_dir)
        config.reasoning_effort = args.openrouter_reasoning
        llm = LLMRouter(config)
    else:
        config = LLMConfig()
        llm = build_mock_llm_client() if config.is_mock else LLMRouter(config)
    if args.fresh and run_dir.exists():
        import shutil

        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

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
        skill_root_base=run_dir / "skills" if args.skill_source == "presets" else None,
        enable_perception=args.enable_perception,
        planning_guidance=MOTION_GUIDANCE if args.motion_guidance else "",
    )
    if args.skill_source == "presets":
        from benchmark.presets import install_for_tasks

        install_for_tasks(loop, [get_task(name) for name in args.tasks])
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

    elapsed = time.time() - start
    out = {
        "config": {
            "model": config.model,
            "service_tier": config.service_tier,
            "program_sha256": llm.digest if isinstance(llm, FixedProgram) else None,
            "reasoning_effort": config.reasoning_effort if not args.replay_program else None,
            "max_tokens": config.max_tokens if not args.replay_program else None,
            "skill_source": args.skill_source,
            "enable_perception": args.enable_perception,
            "motion_guidance": args.motion_guidance,
            "seed_offset": args.seed_offset,
            "val_seed_offset": args.val_seed_offset,
            "max_debug_attempts": args.max_debug_attempts,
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
