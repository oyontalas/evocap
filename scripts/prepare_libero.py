"""Install LIBERO task data once, without retaining a source checkout at runtime."""

import argparse
import filecmp
import os
import shutil
from importlib.util import find_spec
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIRS = {"legacy": "libero", "base": "libero-base", "pro": "libero-pro"}


def _copy_resource(source: Path, dest: Path) -> None:
    """Allow a new environment to reuse the data without replacing existing files."""
    if dest.exists() or dest.is_symlink():
        if not dest.is_file() or not filecmp.cmp(source, dest, shallow=False):
            raise FileExistsError(f"Existing resource differs: {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, dest)


def prepare(source: Path, panda: Path, *, variant: str = "legacy") -> None:
    spec = find_spec("libero")
    if spec is None or spec.origin is None:
        raise RuntimeError("Install the LIBERO package in the active environment first.")
    package = Path(spec.origin).parent
    if variant != "legacy":
        package = package / "libero"
        if not (package / "benchmark" / "__init__.py").is_file():
            raise RuntimeError("This variant requires the upstream libero.libero package.")
    elif (package / "libero" / "__init__.py").is_file():
        raise RuntimeError("For upstream LIBERO or LIBERO-PRO, pass --variant base or --variant pro.")
    package_assets = package / "assets"
    target = ROOT / "data" / DATA_DIRS[variant]
    resources = source / "libero" / "libero"
    # Preserve the robots/panda_description prefix used by Panda mesh URIs.
    copies = {
        resources / name: target / name for name in ("assets", "bddl_files", "init_files")
    }
    copies[panda] = ROOT / "data/robots/panda_description"
    for path in (*copies, panda / "meshes"):
        if not path.is_dir():
            raise FileNotFoundError(path)
    for path in (source / "LICENSE", panda / "urdf/panda.urdf"):
        if not path.is_file():
            raise FileNotFoundError(path)

    # Some LIBERO object constructors use paths relative to the installed
    # package, even when config.yaml supplies a separate assets directory.
    assets = target / "assets"
    if package_assets.is_symlink() or package_assets.exists():
        if package_assets.resolve() != assets.resolve():
            raise FileExistsError(f"Refusing to replace {package_assets}. Use a non-editable install.")
    for src, dst in copies.items():
        for item in src.rglob("*"):
            if item.is_file() and item.suffix not in {".py", ".pyc"}:
                _copy_resource(item, dst / item.relative_to(src))
    _copy_resource(source / "LICENSE", target / "LICENSE")
    (target / "datasets").mkdir(exist_ok=True)
    if not package_assets.is_symlink():
        relative = os.path.relpath(assets.resolve(), package_assets.parent.resolve())
        package_assets.symlink_to(relative, target_is_directory=True)
    print(f"Prepared {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="LIBERO or LIBERO-PRO checkout containing setup.py")
    parser.add_argument(
        "--variant",
        choices=DATA_DIRS,
        default="legacy",
        help="base for upstream LIBERO, pro for upstream LIBERO-PRO, legacy for the flat package",
    )
    parser.add_argument("--panda", type=Path, help="Local panda_description directory for offline setup")
    args = parser.parse_args()
    if args.panda is None:
        from robot_descriptions.panda_description import PACKAGE_PATH

        args.panda = Path(PACKAGE_PATH)
    prepare(args.source, args.panda, variant=args.variant)
