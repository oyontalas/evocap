import os
import runpy
from pathlib import Path

import pytest
import yaml


@pytest.fixture
def configure(monkeypatch):
    # Avoid importing the simulator registry in integrations/__init__.py.
    adapter = Path(__file__).resolve().parents[1] / "integrations" / "libero" / "__init__.py"
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.delenv("LIBERO_CONFIG_PATH", raising=False)
    return runpy.run_path(str(adapter))["_configure_libero"]


def test_local_resources_use_a_private_config(configure, tmp_path):
    root = tmp_path / "data" / "libero"
    for name in ("assets", "bddl_files", "init_files", "datasets"):
        (root / name).mkdir(parents=True)

    configure(root)
    config = Path(os.environ["LIBERO_CONFIG_PATH"]) / "config.yaml"
    assert yaml.safe_load(config.read_text()) == {
        "benchmark_root": str(root),
        "assets": str(root / "assets"),
        "bddl_files": str(root / "bddl_files"),
        "init_states": str(root / "init_files"),
        "datasets": str(root / "datasets"),
    }
    assert not (root / "config.yaml").exists()
    configure(root)
    assert os.environ["LIBERO_CONFIG_PATH"] == str(config.parent)


def test_existing_config_is_preserved(configure, tmp_path, monkeypatch):
    config = tmp_path / "config.yaml"
    config.write_text("assets: custom\n")
    monkeypatch.setenv("LIBERO_CONFIG_PATH", str(tmp_path))

    configure(tmp_path / "missing")
    assert os.environ["LIBERO_CONFIG_PATH"] == str(tmp_path)
    assert config.read_text() == "assets: custom\n"


def test_missing_paths_fail_before_interactive_import(configure, tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError, match="assets"):
        configure(tmp_path)
    assert "LIBERO_CONFIG_PATH" not in os.environ

    monkeypatch.setenv("LIBERO_CONFIG_PATH", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="config.yaml"):
        configure(tmp_path)
    assert not (tmp_path / "config.yaml").exists()
