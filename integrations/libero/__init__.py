from __future__ import annotations

import atexit
import os
import re
from dataclasses import dataclass
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import yaml

from evocap.paths import ROOT

_LIBERO_ROOT = ROOT / "data" / "libero"


def resolve_object_name(description: str, poses: dict[str, Any]) -> str:
    """Match a pose key without silently changing the requested instance."""
    query = "_".join(description.lower().split()).removesuffix("_main")
    if query in poses:
        return query
    if query.endswith("_1") and query[:-2] in poses:
        return query[:-2]

    if query.rpartition("_")[2].isdigit():
        # An explicit index must survive partial matches such as "bowl 2".
        matches = []
        for name in poses:
            instance = name if name.rpartition("_")[2].isdigit() else f"{name}_1"
            if instance.endswith(f"_{query}"):
                matches.append(name)
    else:
        matches = [name for name in poses if query and (query in name or name in query)]
    if len(matches) == 1:
        return matches[0]
    if matches:
        raise KeyError(f"Ambiguous object {description!r}. Choose one of {matches}")
    raise KeyError(f"Object {description!r} not found. Available objects: {list(poses)}")


def _configure_libero(root: Path = _LIBERO_ROOT) -> None:
    """Configure LIBERO before import so it never prompts or writes to ~/.libero."""
    if "LIBERO_CONFIG_PATH" in os.environ:
        config = Path(os.environ["LIBERO_CONFIG_PATH"]) / "config.yaml"
        if not config.is_file():
            raise FileNotFoundError(f"LIBERO_CONFIG_PATH requires an existing file at {config}")
        return

    paths = {
        "benchmark_root": root,
        "assets": root / "assets",
        "bddl_files": root / "bddl_files",
        "init_states": root / "init_files",
        "datasets": root / "datasets",
    }
    for key in ("assets", "bddl_files", "init_states"):
        if not paths[key].is_dir():
            raise FileNotFoundError(
                f"Missing LIBERO resources at {paths[key]}. "
                "Run scripts/prepare_libero.py or set LIBERO_CONFIG_PATH."
            )

    # LIBERO reopens config.yaml during simulation. Keep absolute paths out
    # of the shared dataset and discard them when this process exits.
    directory = TemporaryDirectory(prefix="evocap-libero-")
    atexit.register(directory.cleanup)
    config = Path(directory.name) / "config.yaml"
    config.write_text(yaml.safe_dump({k: str(v) for k, v in paths.items()}), encoding="utf-8")
    os.environ["LIBERO_CONFIG_PATH"] = directory.name


def load_libero_benchmark():
    """Resolve the installed upstream or flat package before importing LIBERO."""
    spec = find_spec("libero")
    if spec is None or spec.origin is None:
        raise ModuleNotFoundError("Install LIBERO or LIBERO-PRO in a separate environment.")
    nested = Path(spec.origin).parent / "libero"
    if (nested / "__init__.py").is_file():
        # Both upstream distributions expose libero.libero. Their installed
        # asset links identify which set of BDDL and initial states belongs
        # to this environment without importing either package prematurely.
        if "LIBERO_CONFIG_PATH" in os.environ:
            _configure_libero()
        else:
            assets = (nested / "assets").resolve()
            for name in ("libero-base", "libero-pro"):
                root = ROOT / "data" / name
                if (root / "assets").resolve() == assets:
                    _configure_libero(root)
                    break
            else:
                raise FileNotFoundError("Run scripts/prepare_libero.py with --variant base or pro.")
        return import_module("libero.libero.benchmark")
    _configure_libero()
    return import_module("libero.benchmark")


@dataclass
class LiberoHandle:
    env: Any
    suite_name: str
    task_id: int
    task_language: str
    init_states: Any

    def reset(self, seed: int | None = None) -> tuple[Any, dict[str, Any]]:
        self.env.seed(seed)
        obs = self.env.reset()
        if self.init_states is None or not len(self.init_states):
            return obs, {}
        # set_init_state already regenerates observations. A second reset
        # would randomize the scene and discard the selected benchmark state.
        index = (seed or 0) % len(self.init_states)
        obs = self.env.set_init_state(self.init_states[index])
        return obs, {"init_state_index": index}

    def step(self, action: list[float]) -> tuple[Any, float, bool, dict[str, Any]]:
        obs, reward, done, info = self.env.step(action)
        return obs, float(reward), bool(done), info


def _extract_language_from_bddl(bddl_path: str) -> str | None:
    try:
        with open(bddl_path, "r") as f:
            content = f.read()
        match = re.search(r"\(:language\s+(.*?)\)", content, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()
    except Exception as e:
        print(f"Warning: Could not extract language from {bddl_path}: {e}")
    return None


def load_libero_task(
    suite_name: str,
    task_id: int,
    cam_w: int = 128,
    cam_h: int = 128,
    controller: str = "OSC_POSE",
    horizon: int = 1000,
    control_freq: int = 20,
    camera_depths: bool = True,
    use_camera_obs: bool = True,
) -> LiberoHandle:
    """Load a LIBERO task using OffScreenRenderEnv.

    Reference: https://github.com/Lifelong-Robot-Learning/LIBERO
    """
    benchmark = load_libero_benchmark()
    suites = benchmark.get_benchmark_dict()
    if suite_name not in suites:
        raise ValueError(f"Suite {suite_name!r} unavailable in this LIBERO installation. Check the variant.")
    task_suite = suites[suite_name]()
    task = task_suite.get_task(task_id)
    bddl_file_path = task_suite.get_task_bddl_file_path(task_id)
    if not Path(bddl_file_path).is_file():
        raise FileNotFoundError(f"LIBERO task definition not found at {bddl_file_path}")

    import numpy as np
    import torch

    # The upstream releases store NumPy float64 arrays in .pruned_init.
    # Support PyTorch's weights-only loader without disabling it globally.
    with torch.serialization.safe_globals(
        [np.core.multiarray._reconstruct, np.ndarray, np.dtype, np.dtypes.Float64DType]
    ):
        init_states = task_suite.get_task_init_states(task_id)

    env_args = {
        "bddl_file_name": bddl_file_path,
        "camera_heights": cam_h,
        "camera_widths": cam_w,
        "controller": controller,
        "horizon": horizon,
        "control_freq": control_freq,
        "camera_depths": camera_depths,
        "use_camera_obs": use_camera_obs,
    }
    envs = import_module("..envs", package=benchmark.__package__)
    env = envs.OffScreenRenderEnv(**env_args)
    env.seed(0)

    # Try to extract language from BDDL file directly
    task_language = _extract_language_from_bddl(bddl_file_path)
    if not task_language:
        task_language = task.language

    handle = LiberoHandle(
        env=env,
        suite_name=suite_name,
        task_id=task_id,
        task_language=task_language,
        init_states=init_states,
    )
    return handle
