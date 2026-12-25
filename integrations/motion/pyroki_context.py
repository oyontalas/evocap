from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from evocap.paths import ROOT

try:
    import pyroki as pk  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    pk = None  # type: ignore[assignment]

try:
    from robot_descriptions.loaders.yourdfpy import load_robot_description  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    load_robot_description = None  # type: ignore[assignment]

"""Per-process cached PyRoKI context to avoid repeated JIT recompiles.

This module constructs and memoizes the heavy PyRoKI objects (robot model and
collision model). Reusing the same Python objects across environment instances
within a worker process prevents JAX/XLA from retracing and recompiling the IK
solver on every env spawn, which can exhaust memory.
"""


@dataclass(frozen=True)
class PyrokiContext:
    """Holds shared PyRoKI objects that should be reused within a process."""

    robot: Any
    robot_coll: Any
    target_link_name: str


def load_urdf(robot_urdf_or_name: str) -> Any:
    """Use the local Panda model when available, including its package-relative meshes."""
    panda = ROOT / "data/robots/panda_description/urdf/panda.urdf"
    if robot_urdf_or_name == "panda_description" and panda.is_file():
        robot_urdf_or_name = str(panda)
    if os.path.isfile(robot_urdf_or_name):
        import yourdfpy

        return yourdfpy.URDF.load(robot_urdf_or_name)
    if load_robot_description is None:
        raise RuntimeError("Install robot_descriptions or provide a local URDF.")
    return load_robot_description(robot_urdf_or_name)


@lru_cache(maxsize=8)
def get_pyroki_context(
    robot_urdf_or_name: str = "panda_description",
    *,
    target_link_name: str = "panda_hand",
) -> PyrokiContext:
    """Return a cached PyRoKI context for the given robot and target link.

    Args:
        robot_urdf_or_name: Filesystem path to a URDF, or a name that
            `robot_descriptions` can resolve (e.g., "panda_description").
        target_link_name: End-effector link name.

    Returns:
        PyrokiContext with constructed `pk.Robot` and `pk.collision.RobotCollision`.

    Notes:
        - The returned objects are cached per-process; callers must not mutate
          them in ways that affect JAX-pytree structure.
    """
    if pk is None:
        raise RuntimeError("pyroki not installed; install with robotics extras")
    urdf = load_urdf(robot_urdf_or_name)
    robot = pk.Robot.from_urdf(urdf)
    robot_coll = pk.collision.RobotCollision.from_urdf(urdf)
    return PyrokiContext(robot=robot, robot_coll=robot_coll, target_link_name=target_link_name)


__all__ = ["PyrokiContext", "get_pyroki_context", "load_urdf"]
