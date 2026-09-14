"""Install/refresh the predefined, hand-authored skills into one or more
skill libraries.

Usage::

    .venv/bin/python scripts/install_preset_skills.py --platform robosuite
    # or target specific skill_group(s) explicitly:
    .venv/bin/python scripts/install_preset_skills.py --platform robosuite --skill-groups cube_manipulation

    # LIBERO-PRO tasks need the LIBERO venv (see envs/simulators/__init__.py's
    # "NOTE: Can only have one of Robosuite or LIBERO installed at a time!"):
    LIBERO_CONFIG_PATH=/path/to/.libero \\
        /path/to/.venv-libero/bin/python scripts/install_preset_skills.py --platform libero

Idempotent -- safe to re-run any time the preset skill code in
``benchmark.presets``/``benchmark.presets_libero`` changes; it just
re-upserts the (still ``predefined=True``, still Evolver-protected) records.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import tyro  # noqa: E402

from benchmark.tasks import get_task, list_tasks  # noqa: E402
from evocap.skills.library import SkillLibrary, default_skill_root  # noqa: E402


def _skill_groups_for_platform(platform: str) -> tuple[str, ...]:
    """Every distinct ``skill_key()`` across this *platform's* registered
    benchmark tasks -- computed from ``benchmark.tasks`` rather than
    hardcoded, so this never silently goes stale when a task's
    ``skill_group`` changes (several task names commonly share one
    skill_group, e.g. all four cube-manipulation tasks do by default).
    Filtered by platform since two different platforms' tasks are never
    installed into the same run (see this script's ``main``)."""
    return tuple(sorted({
        get_task(name).skill_key() for name in list_tasks() if get_task(name).platform == platform
    }))


@dataclass
class Args:
    platform: str = "robosuite"
    # Empty tuple means "every skill_group registered for `platform`" --
    # computed lazily in ``main`` (not as a dataclass ``default_factory``)
    # since it depends on ``platform``, which tyro only knows once parsing
    # is complete.
    skill_groups: tuple[str, ...] = ()


def main(args: Args) -> None:
    if args.platform == "libero":
        from benchmark.presets_libero import register_libero_preset_skills as register_fn
    else:
        from benchmark.presets import register_preset_skills as register_fn

    groups = args.skill_groups or _skill_groups_for_platform(args.platform)
    for group in groups:
        root = default_skill_root(args.platform, group)
        library = SkillLibrary(root)
        register_fn(library, platform=args.platform)
        library.save()
        print(f"[install_preset_skills] {args.platform}/{group}: {root}")
        print(library.summary())
        print()


if __name__ == "__main__":
    main(tyro.cli(Args))
