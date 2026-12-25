"""Render short demo videos of SelfCAP-generated code executing.

Rebuilds a render-enabled env (offscreen MuJoCo camera, no on-screen
display needed -- set ``MUJOCO_GL=egl``), re-executes a handful of
interesting trials from a previous ``run_basic_experiment.py`` report (by
default: a real ExecutorAgent-generated success for each of
``cube_lift``/``cube_stack``/``cube_restack``), and saves each as an mp4.

Re-executing (rather than recording live during the main experiment run) is
deliberate: the main run builds envs with ``enable_render=False`` since the
privileged control API doesn't need a camera at all, so recording video
inline would slow down every trial. Re-running specific, already-known-
interesting seeds/code strings with rendering enabled keeps the actual
self-improvement loop fast while still producing a representative visual
replay of the same generated code. Replaying ``report.json``'s
``(task_name, iteration)`` trials reproduces the same cube placement the
original run saw (see ``envs/simulators/robosuite_cube_lift.py``'s reset()
docstring for the determinism fix this relies on).

Usage:

    python scripts/record_demo_video.py
    python scripts/record_demo_video.py --report runs/basic_experiment/report.json
"""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import json
from dataclasses import dataclass, field
from pathlib import Path

import imageio.v2 as imageio
import tyro

from selfcap.benchmark.env_factory import build_env
from selfcap.llm.mock import _LIFT_TEMPLATE_BUGGY_TYPO, _LIFT_TEMPLATE_GOOD


@dataclass
class Clip:
    task_name: str
    seed: int
    code: str
    label: str


@dataclass
class Args:
    report: str = "runs/basic_experiment/report.json"
    output_dir: str = "runs/basic_experiment/videos"
    fps: int = 20
    # robosuite camera to render from -- "agentview" gives a nicer angled
    # view than the default top-down "robot0_robotview" wrist-adjacent
    # camera used during normal (non-video) trials.
    camera: str = "agentview"
    # Which (task_name, iteration) trials from the report to render, and a
    # short label for the output filename. iteration == seed in
    # run_basic_experiment.py's default (seed_offset=0).
    clips: list[str] = field(
        default_factory=lambda: [
            "cube_lift:4:success",
            "cube_stack:2:success",
            "cube_restack:2:success",
        ]
    )
    # An explicit, deterministic before/after pair illustrating
    # SummarizerAgent.debug_fix, independent of the report: the same cube
    # placement (fixed seed), first with a bug the mock LLM sometimes
    # injects (never opening the gripper before grasping), then with the
    # corrected code.
    include_debug_fix_demo: bool = True
    debug_fix_seed: int = 0


def _load_clips(report_path: Path, clip_specs: list[str]) -> list[Clip]:
    data = json.loads(report_path.read_text())
    trials_by_key = {(t["task_name"], t["iteration"]): t for t in data["trials"]}
    clips = []
    for spec in clip_specs:
        task_name, iteration_str, label = spec.split(":")
        iteration = int(iteration_str)
        trial = trials_by_key.get((task_name, iteration))
        if trial is None:
            raise KeyError(f"No trial found for task={task_name} iteration={iteration} in {report_path}")
        clips.append(Clip(task_name=task_name, seed=iteration, code=trial["code"], label=label))
    return clips


def _debug_fix_demo_clips(seed: int) -> list[Clip]:
    return [
        Clip(
            task_name="cube_lift",
            seed=seed,
            # A NameError typo (``grasp_position`` instead of ``grasp_pos``)
            # -- the arm successfully grasps the cube, then the code raises
            # before the lift motion, so it visibly just sits there holding
            # the cube instead of lifting it.
            code=_LIFT_TEMPLATE_BUGGY_TYPO.format(primary="red cube"),
            label="1_before_debug_fix_bug",
        ),
        Clip(
            task_name="cube_lift",
            seed=seed,
            code=_LIFT_TEMPLATE_GOOD.format(primary="red cube"),
            label="2_after_debug_fix",
        ),
    ]


def record_clip(clip: Clip, *, fps: int, output_dir: Path, camera: str = "agentview") -> bool:
    """Record ``clip`` to an mp4. Returns whether the trial succeeded."""
    env = build_env(clip.task_name, enable_render=True)
    env.low_level_env.save_camera_name = camera
    env.reset(seed=clip.seed)
    env.enable_video_capture(True)
    obs, reward, terminated, truncated, info = env.step(clip.code)
    frames = env.get_video_frames()

    success = bool(info.get("task_completed"))
    status = "OK" if success else "FAIL"
    out_path = output_dir / f"{clip.task_name}_seed{clip.seed}_{clip.label}_{status}.mp4"
    imageio.mimwrite(out_path, frames, fps=fps, macro_block_size=None)
    print(
        f"[{clip.task_name} seed={clip.seed} {clip.label}] reward={float(reward):.3f} "
        f"task_completed={success} frames={len(frames)} -> {out_path}"
    )
    return success


def main(args: Args) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    clips = _load_clips(Path(args.report), args.clips)
    if args.include_debug_fix_demo:
        clips = _debug_fix_demo_clips(args.debug_fix_seed) + clips
    for clip in clips:
        record_clip(clip, fps=args.fps, output_dir=output_dir, camera=args.camera)


if __name__ == "__main__":
    main(tyro.cli(Args))
