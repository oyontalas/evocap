from types import SimpleNamespace

import pytest

from evocap import paths
from scripts import prepare_libero


def test_workspace_links_and_dotenv(tmp_path, monkeypatch):
    root = tmp_path / "checkout"
    root.mkdir()
    (tmp_path / "logs").mkdir()
    (root / "logs").symlink_to("../logs")
    monkeypatch.setattr(paths, "ROOT", root)
    monkeypatch.chdir(tmp_path)
    assert paths.run_directory("trial").resolve() == tmp_path / "logs/runs/trial"

    monkeypatch.setattr(paths.os, "environ", {"OVERRIDE": "explicit"})
    (tmp_path / ".env").write_text("OUTER=value\n")
    paths.load_env_file()
    (root / ".env").write_text('OVERRIDE=file\nLOCAL="from file"\n')
    paths.load_env_file()
    assert paths.os.environ == {"OVERRIDE": "explicit", "LOCAL": "from file"}


def test_run_cleanup_stays_under_logs(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "ROOT", tmp_path)
    runs = tmp_path / "logs/runs"
    runs.mkdir(parents=True)
    (runs / "linked").symlink_to(tmp_path)
    assert paths.run_directory("group/trial") == runs / "group/trial"
    for name in ("", ".", "..", "../elsewhere", str(tmp_path), "linked", "linked/trial"):
        with pytest.raises(ValueError):
            paths.run_directory(name)


def test_prepare_libero_reuses_data_and_preserves_existing_files(tmp_path, monkeypatch):
    source = tmp_path / "source"
    panda = tmp_path / "panda_description"
    package = tmp_path / "env/libero"
    package.mkdir(parents=True)
    monkeypatch.setattr(prepare_libero, "ROOT", tmp_path / "checkout")
    spec = SimpleNamespace(origin=str(package / "__init__.py"))
    monkeypatch.setattr(prepare_libero, "find_spec", lambda name: spec)
    for name in ("assets", "bddl_files", "init_files"):
        directory = source / "libero/libero" / name
        directory.mkdir(parents=True)
        (directory / "resource").write_text("original")
        (directory / "helper.py").write_text("# upstream script")
    (source / "LICENSE").write_text("test")
    (panda / "meshes").mkdir(parents=True)
    (panda / "urdf").mkdir()
    (panda / "urdf/panda.urdf").write_text("test")

    prepare_libero.prepare(source, panda)
    prepare_libero.prepare(source, panda)
    link = package / "assets"
    assert link.is_symlink() and not link.readlink().is_absolute()
    assert link.resolve() == tmp_path / "checkout/data/libero/assets"
    assert not (link / "helper.py").exists()
    (link / "resource").write_text("local")
    with pytest.raises(FileExistsError):
        prepare_libero.prepare(source, panda)
    assert (link / "resource").read_text() == "local"
