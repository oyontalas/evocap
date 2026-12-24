import os
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

from benchmark.tasks import get_task
from scripts import prepare_libero


@pytest.fixture
def adapter(monkeypatch):
    # Keep simulator imports optional for the regular test environment.
    path = Path(__file__).resolve().parents[1] / "integrations/libero/__init__.py"
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.delenv("LIBERO_CONFIG_PATH", raising=False)
    return runpy.run_path(str(path))["load_libero_task"].__globals__


@pytest.mark.parametrize("variant", ["base", "pro"])
def test_upstream_assets_and_benchmark_use_same_data(variant, adapter, tmp_path, monkeypatch):
    root = tmp_path / "checkout"
    source = tmp_path / "source"
    panda = root / "data/robots/panda_description"
    (panda / "meshes").mkdir(parents=True)
    (panda / "urdf").mkdir()
    (panda / "urdf/panda.urdf").touch()
    for name in ("assets", "bddl_files", "init_files"):
        directory = source / "libero/libero" / name
        directory.mkdir(parents=True)
        (directory / "fixture").write_text(variant)
    (source / "LICENSE").touch()

    package = tmp_path / "venv/libero/libero"
    (package / "benchmark").mkdir(parents=True)
    (package / "benchmark/__init__.py").touch()
    (package / "__init__.py").touch()
    spec = SimpleNamespace(origin=str(package.parent / "__init__.py"))
    monkeypatch.setattr(prepare_libero, "find_spec", lambda _: spec)
    monkeypatch.setattr(prepare_libero, "ROOT", root)
    monkeypatch.setitem(adapter, "find_spec", lambda _: spec)
    monkeypatch.setitem(adapter, "ROOT", root)
    monkeypatch.setitem(adapter, "import_module", lambda name: name)

    with pytest.raises(FileNotFoundError, match="prepare_libero"):
        adapter["load_libero_benchmark"]()
    with pytest.raises(RuntimeError, match="--variant"):
        prepare_libero.prepare(source, panda)
    prepare_libero.prepare(source, panda, variant=variant)
    assets = package / "assets"
    assert assets.is_symlink() and not assets.readlink().is_absolute()
    assert adapter["load_libero_benchmark"]() == "libero.libero.benchmark"
    config = yaml.safe_load((Path(os.environ["LIBERO_CONFIG_PATH"]) / "config.yaml").read_text())
    assert assets.resolve() == Path(config["assets"]) == root / "data" / f"libero-{variant}" / "assets"
    assert (Path(config["init_states"]) / "fixture").read_text() == variant


def test_reset_keeps_selected_state_and_its_observation(adapter):
    env = Mock()
    env.set_init_state.side_effect = lambda state: {"position": state}
    handle = adapter["LiberoHandle"](env, "libero_object", 0, "pick up", list(range(50)))
    for seed, index in ((0, 0), (500025, 25), (500000, 0), (None, 0)):
        env.reset_mock()
        obs, info = handle.reset(seed)
        assert obs == {"position": index}
        assert info["init_state_index"] == index
        env.reset.assert_called_once()
        env.set_init_state.assert_called_once_with(index)
    handle.init_states = []
    assert handle.reset(0) == (env.reset.return_value, {})


def test_missing_suite_fails_before_importing_envs(adapter, monkeypatch):
    benchmark = SimpleNamespace(get_benchmark_dict=lambda: {"libero_object": object})
    monkeypatch.setitem(adapter, "load_libero_benchmark", lambda: benchmark)
    imports = Mock()
    monkeypatch.setitem(adapter, "import_module", imports)
    with pytest.raises(ValueError, match="libero_object_swap"):
        adapter["load_libero_task"]("libero_object_swap", 0)
    imports.assert_not_called()


def test_pose_queries_preserve_instance_indices(adapter):
    resolve = adapter["resolve_object_name"]
    poses = {"akita_black_bowl": None, "akita_black_bowl_2": None, "plate": None}
    for key in poses:
        assert resolve(key, poses) == key
    assert resolve("bowl 1", poses) == "akita_black_bowl"
    assert resolve("akita_black_bowl_1", poses) == "akita_black_bowl"
    assert resolve("black bowl 2", poses) == "akita_black_bowl_2"
    with pytest.raises(KeyError, match="Ambiguous"):
        resolve("bowl", poses)
    with pytest.raises(KeyError, match="not found"):
        resolve("akita_black_bowl_3", poses)


@pytest.mark.parametrize("render", [True, False])
def test_benchmark_camera_observations_follow_render_flag(monkeypatch, render):
    module = SimpleNamespace(FrankaLiberoTask=lambda **kwargs: kwargs)
    monkeypatch.setitem(sys.modules, "envs.simulators.libero", module)
    task = get_task("libero_spatial_swap_0")
    options = task.env_factory(25, task.max_steps, enable_render=render)
    assert options["use_camera_obs"] is render
    assert options["suite_name"] == "libero_spatial_swap"
    assert options["task_id"] == 0


@pytest.mark.parametrize("name", ["libero_object_swap_0", "libero_object_task_0", "libero_spatial_swap_0"])
def test_perturbations_share_skills_and_use_bddl_instruction(name):
    task = get_task(name)
    assert task.platform == "libero"
    assert task.skill_group == get_task("libero_object_0").skill_group
    assert task.fallback_task_prompt == ""
