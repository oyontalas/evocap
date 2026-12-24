"""Checkout-local configuration and outputs shared by the entry points."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_directory(name: str) -> Path:
    """Keep --fresh and ablation cleanup within the named run under logs/runs."""
    relative = Path(name)
    if not relative.parts or relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Expected a relative run name, got {name!r}")
    path = ROOT / "logs" / "runs"
    for part in relative.parts:
        path = path / part
        if path.is_symlink():
            raise ValueError(f"Refusing to follow a symlink in the run name: {path}")
    return path


def load_env_file() -> None:
    """Load only this checkout's .env, keeping explicit environment overrides."""
    path = ROOT / ".env"
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.strip().partition("=")
            if sep and key.strip() and not key.startswith("#"):
                os.environ.setdefault(key.strip(), value.strip().strip("'\""))
