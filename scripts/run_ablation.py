"""Cold-vs-warm ablation: does the accumulated skill library actually
transfer to new, unseen seeds?

"Warm" starts from a *copy* of the repo-level, persistent skill library
(``evocap/skills/<platform>/<task>/`` -- see
``evocap.skills.library.default_skill_root``), which also carries every
distilled TEXT-kind principle, and runs *new* held-out seeds against it.
"Cold" runs the exact same held-out seeds, same task list, same LLM, but
starting from a totally empty skill library. Both conditions run every
trial with the skill library *frozen* (no further distillation or
governance during the ablation itself -- see ``run_trial(freeze=True)``), so
the comparison isolates exactly one variable: what was already learned
before this ablation started. The gap between the two success rates is the
self-improvement loop's actual, held-out payoff -- not just "the model got
lucky on later seeds" (both conditions use identical seeds).

Usage::

    .venv/bin/python scripts/run_ablation.py \\
        --ablation-name real_run1_ablation --num-seeds-per-task 3
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import tyro  # noqa: E402

from benchmark import get_task  # noqa: E402
from benchmark.mock_fixtures import build_mock_llm_client  # noqa: E402
from benchmark.tool_registry import build_robosuite_tool_registry  # noqa: E402
from evocap.agents.orchestrator import SelfImprovementLoop  # noqa: E402
from evocap.llm.config import LLMConfig  # noqa: E402
from evocap.llm.router import LLMRouter  # noqa: E402
from evocap.skills.library import default_skill_root  # noqa: E402


@dataclass
class Args:
    ablation_name: str = "real_run1_ablation"
    """Subdirectory of runs/ to write both cold/ and warm/ ablation copies + results to."""

    tasks: tuple[str, ...] = ("cube_lift", "cube_stack", "cube_restack", "cube_tower")
    num_seeds_per_task: int = 3
    held_out_seed_base: int = 500_000  # far outside any training seed range
    max_debug_attempts: int = 2
    sandbox_timeout_s: float = 240.0

    record_video: bool = False
    """If True, also render + save an MP4 of each ablation trial's episode under
    runs/<ablation-name>/{cold,warm}/videos/."""


def _run_condition(
    name: str, run_dir: Path, skill_root_base: Path, llm, tasks: list[str], seeds_per_task: int, seed_base: int, args: Args
) -> list[dict]:
    loop = SelfImprovementLoop(
        llm,
        run_dir,
        task_lookup=get_task,
        tool_registry_factory=build_robosuite_tool_registry,
        max_debug_attempts=args.max_debug_attempts,
        sandbox_timeout_s=args.sandbox_timeout_s,
        record_video=args.record_video,
        skill_root_base=skill_root_base,
    )
    records = []
    seed = seed_base
    for task_name in tasks:
        task = get_task(task_name)
        for _ in range(seeds_per_task):
            # freeze=True: this ablation measures pure transfer of whatever
            # skills/experience each condition started with, not additional
            # learning that happens to occur mid-ablation.
            traj = loop.run_trial(task, seed, round_idx=0, freeze=True)
            video_path = loop.history.trials[-1].video_path if loop.history.trials else None
            print(
                f"[{name}] task={task_name} seed={seed} success={traj.success} "
                f"reward={traj.reward:.3f} attempts={traj.num_attempts}"
                + (f" video={video_path}" if video_path else ""),
                flush=True,
            )
            records.append(
                {
                    "condition": name,
                    "task": task_name,
                    "seed": seed,
                    "success": traj.success,
                    "reward": traj.reward,
                    "num_attempts": traj.num_attempts,
                    "video_path": video_path,
                }
            )
            seed += 1
    return records


def main(args: Args) -> None:
    runs_root = Path(__file__).resolve().parent.parent / "runs"

    ablation_dir = runs_root / args.ablation_name
    if ablation_dir.exists():
        shutil.rmtree(ablation_dir)
    ablation_dir.mkdir(parents=True)

    cold_dir = ablation_dir / "cold"
    warm_dir = ablation_dir / "warm"
    cold_skill_root = cold_dir / "skills"  # left empty -- fresh SkillLibrary per task
    warm_skill_root = warm_dir / "skills"

    # Warm condition operates on a *copy* of each distinct (platform,
    # skill_group)'s persistent, repo-level skill library (never the shared
    # original -- this script must never mutate what future training runs
    # will build on). Distilled TEXT-kind principles live inside this same
    # skill library now (not a separate run-scoped store), so copying the
    # library is sufficient to warm-start both. Several task names can share
    # one skill_group (e.g. all four cube-manipulation tasks do by default),
    # so dedupe by the resolved key first: copying the same source dir on
    # top of an already-copied destination would otherwise raise
    # (shutil.copytree refuses to overwrite an existing directory).
    seen_keys: set[tuple[str, str]] = set()
    n_copied = 0
    for task_name in args.tasks:
        task = get_task(task_name)
        key = (task.platform, task.skill_key())
        if key in seen_keys:
            continue
        seen_keys.add(key)
        src = default_skill_root(task.platform, task.skill_key())
        if not src.exists():
            continue
        dst = warm_skill_root / task.platform / task.skill_key()
        shutil.copytree(src, dst)
        n_copied += 1
    print(f"[run_ablation] warm-started skills for {n_copied} distinct skill-group(s) covering {len(args.tasks)} task(s) from the shared library")
    warm_dir.mkdir(parents=True, exist_ok=True)

    config = LLMConfig()
    llm = build_mock_llm_client() if config.is_mock else LLMRouter(config)
    print(f"[run_ablation] model={config.model} is_mock={config.is_mock}")

    start = time.time()
    cold_records = _run_condition(
        "cold", cold_dir, cold_skill_root, llm, list(args.tasks), args.num_seeds_per_task, args.held_out_seed_base, args
    )
    warm_records = _run_condition(
        "warm", warm_dir, warm_skill_root, llm, list(args.tasks), args.num_seeds_per_task, args.held_out_seed_base, args
    )
    elapsed = time.time() - start

    def _rate(records: list[dict], task: str | None = None) -> float:
        rel = [r for r in records if task is None or r["task"] == task]
        return sum(r["success"] for r in rel) / len(rel) if rel else float("nan")

    summary = {"overall": {"cold": _rate(cold_records), "warm": _rate(warm_records)}}
    for t in args.tasks:
        summary[t] = {"cold": _rate(cold_records, t), "warm": _rate(warm_records, t)}

    print("\n=== Cold vs Warm success rate ===")
    for k, v in summary.items():
        print(f"  {k:14s} cold={v['cold']:.2f}  warm={v['warm']:.2f}")

    out = {
        "config": asdict(args),
        "elapsed_s": elapsed,
        "records": cold_records + warm_records,
        "summary": summary,
    }
    out_path = ablation_dir / "ablation_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n[run_ablation] done in {elapsed:.1f}s. Results written to {out_path}")


if __name__ == "__main__":
    main(tyro.cli(Args))
