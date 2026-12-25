"""Builds a runnable ``CodeExecutionEnvBase`` for a :class:`BenchmarkTask`.

Bypasses the YAML/``_target_``-instantiation config path
(``selfcap.envs.configs``, copied from cap-x but not used by this project's
own runner -- see README for why) and constructs the task's
``CodeExecEnvConfig`` directly in Python, forcing ``privileged=True`` and
``enable_render=False`` so no camera/offscreen-renderer setup is needed for
the ground-truth-state control API this project exercises.
"""

from __future__ import annotations

from selfcap.benchmark.tasks import BenchmarkTask, get_task
from selfcap.envs.tasks.base import CodeExecEnvConfig, CodeExecutionEnvBase
from selfcap.envs.tasks.franka.franka_cube_restack import FrankaRestackCodeEnv
from selfcap.envs.tasks.franka.franka_lift import FrankaLiftCodeEnv
from selfcap.envs.tasks.franka.franka_pick_place import FrankaPickPlaceCodeEnv

_CODE_ENV_CLASSES: dict[str, type[CodeExecutionEnvBase]] = {
    "cube_lift": FrankaLiftCodeEnv,
    "cube_stack": FrankaPickPlaceCodeEnv,
    "cube_restack": FrankaRestackCodeEnv,
}


def build_env(task_name: str, *, enable_render: bool = False) -> CodeExecutionEnvBase:
    """Build a runnable env for ``task_name``.

    ``enable_render=False`` (default) is what the self-improvement loop
    itself uses -- the privileged API needs no camera/offscreen-renderer at
    all. Pass ``enable_render=True`` to get an offscreen-camera-enabled env
    instead, e.g. for ``scripts/record_demo_video.py``; note this builds a
    *separate*, non-shared low-level env instance (see ``selfcap.envs.base.
    get_env``'s ``lru_cache`` key), so it won't interfere with an
    already-running, non-rendering experiment.
    """
    task: BenchmarkTask = get_task(task_name)
    if not task.runnable:
        raise ValueError(f"Task '{task_name}' is not runnable in this project's lean setup: {task.notes}")
    if task_name not in _CODE_ENV_CLASSES:
        raise ValueError(f"No CodeExecutionEnvBase wired up for task '{task_name}' yet.")

    cfg = CodeExecEnvConfig(
        low_level=task.low_level_env,
        apis=[task.api],
        privileged=True,
        enable_render=enable_render,
    )
    return _CODE_ENV_CLASSES[task_name](cfg)


__all__ = ["build_env"]
