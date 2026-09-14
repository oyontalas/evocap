"""Standalone, real-services end-to-end verification of the preset
``localize_object_3d`` / ``segment_pixel_center`` skills.

Not part of ``pytest tests/`` (those stay fast/offline/mock-only) -- this
spins up a real, rendering-enabled Robosuite env and calls the real SAM3
segmentation service, so it needs:

    1. SAM3 running:   /home/ubuntu/anaconda3/envs/vllm/bin/python evocap/serving/launch_sam3_server.py
    2. This env's own venv (has robosuite but not torch/SAM3 -- it only
       talks to the SAM3 service over HTTP): run this script with it.

Usage::

    .venv/bin/python scripts/verify_localization_skill.py --task cube_lift --text-prompt "red cube" --num-trials 5
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import tyro  # noqa: E402

from benchmark.presets import register_preset_skills  # noqa: E402
from benchmark.tasks import get_task  # noqa: E402
from evocap.skills.library import SkillLibrary, default_skill_root  # noqa: E402
from tools.perception_services import build_perception_tool_registry  # noqa: E402
from tools.robosuite.camera import build_camera_tool_registry  # noqa: E402
from tools.robosuite.privileged import build_privileged_tool_registry  # noqa: E402


@dataclass
class Args:
    task: str = "cube_lift"
    text_prompt: str = "red cube"
    num_trials: int = 5
    seed_offset: int = 700_000
    tolerance_m: float = 0.06
    """Max allowed distance (meters, robot base frame) between the skill's
    3D estimate and the simulator's own ground-truth object position."""


def main(args: Args) -> None:
    task = get_task(args.task)
    library = SkillLibrary(default_skill_root(task.platform, task.skill_key()))
    register_preset_skills(library, platform=task.platform)

    errors: list[float] = []
    failures = 0
    for i in range(args.num_trials):
        seed = args.seed_offset + i
        env = task.env_factory(seed, task.max_steps, enable_render=True)
        env.reset(seed=seed)

        control_tools = build_privileged_tool_registry(env)
        camera_tools = build_camera_tool_registry(env)
        perception_tools = build_perception_tool_registry(include=("segment_object", "estimate_depth"))
        tools = control_tools.merge(camera_tools, perception_tools)

        namespace: dict = {}
        tools.bind_into_namespace(namespace)
        library.inject_into_namespace(namespace, atomic_tools=tools.as_callables())

        # ``inject_into_namespace`` binds each skill's *class* under its
        # class_name (not a ready-made instance) -- construct the
        # dependency chain ourselves here exactly as generated code would.
        # ``LocalizeObjectPointCloud``'s 4 dependencies are all atomic
        # tools, auto-wired in via ``atomic_tools=`` above, so it's
        # zero-argument; ``LocalizeObject3D`` needs an actual
        # ``LocalizeObjectPointCloud`` *skill* instance, which is never
        # auto-wired.
        point_cloud_skill = namespace["LocalizeObjectPointCloud"]()
        localize_object_3d = namespace["LocalizeObject3D"](localize_object_point_cloud=point_cloud_skill)
        estimated = localize_object_3d(args.text_prompt)

        gt = np.asarray(env.get_observation()["cube_poses"]["primary"][:3], dtype=np.float64)

        if estimated is None:
            print(f"[trial {i}] seed={seed}  FAILED: localize_object_3d returned None (ground truth={gt})")
            failures += 1
            continue

        err = float(np.linalg.norm(np.asarray(estimated) - gt))
        errors.append(err)
        status = "OK" if err <= args.tolerance_m else "OUT OF TOLERANCE"
        print(f"[trial {i}] seed={seed}  estimated={np.round(estimated, 3)} gt={np.round(gt, 3)} err={err:.4f}m  {status}")

    print()
    if errors:
        print(f"Mean error: {np.mean(errors):.4f}m  Max error: {np.max(errors):.4f}m  over {len(errors)}/{args.num_trials} successful localizations")
    print(f"Failures (returned None): {failures}/{args.num_trials}")
    n_within_tol = sum(1 for e in errors if e <= args.tolerance_m)
    print(f"Within tolerance ({args.tolerance_m}m): {n_within_tol}/{args.num_trials}")


if __name__ == "__main__":
    main(tyro.cli(Args))
