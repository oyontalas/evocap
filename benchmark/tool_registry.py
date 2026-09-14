"""Per-platform tool-registry factories for the validation benchmark.

Builds the per-episode :class:`~tools.base.ToolRegistry` a trial binds into
its sandbox namespace -- exactly the ``tool_registry_factory`` callable
shape :class:`~evocap.agents.orchestrator.SelfImprovementLoop` expects (see
its module docstring), so the algorithm core never imports
``tools.robosuite``/``tools.libero``/``tools.perception_services`` directly.
Entry-point scripts (``evocap/scripts/*.py``) pass one of
:func:`build_robosuite_tool_registry`/:func:`build_libero_tool_registry` (or
the platform-dispatching :func:`build_tool_registry`) in as that factory.

Each platform's factory does its own ``tools.<platform>`` import inside the
function body rather than at module top, for the same reason
``benchmark.tasks``'s ``env_factory`` closures do: Robosuite and LIBERO need
mutually incompatible robosuite forks in the same venv (see
``envs/simulators/__init__.py``), so this module -- like ``benchmark.tasks``
-- must stay importable regardless of which one venv you're actually
running in.
"""

from __future__ import annotations

import traceback
from typing import Any

from tools.base import ToolRegistry
from tools.perception_services import build_perception_tool_registry


def build_robosuite_tool_registry(env: Any, enable_perception: bool) -> ToolRegistry:
    """Privileged ground-truth control tools always; camera capture + the
    perception-service clients merged in on top when ``enable_perception``.

    Best-effort on the perception half: an env that can't actually stand up
    the cameras this asks for (e.g. renderer misconfiguration, a perception
    service not running) shouldn't take down the whole trial -- fall back to
    control-only tools instead of crashing here. Every skill's *class* still
    gets bound into the namespace regardless (``SkillLibrary.inject_into_namespace``
    binds classes unconditionally, it doesn't resolve dependencies at
    injection time -- see its docstring), so a perception-dependent skill
    referencing a now-missing atomic tool will only fail once generated code
    actually tries to construct/call it, as a normal sandbox exception
    ``ExecutorAgent.debug_fix`` can react to.
    """
    from tools.robosuite.camera import build_camera_tool_registry
    from tools.robosuite.privileged import build_privileged_tool_registry

    tools = build_privileged_tool_registry(env)
    if enable_perception:
        try:
            tools = tools.merge(build_camera_tool_registry(env), build_perception_tool_registry())
        except Exception:  # noqa: BLE001
            traceback.print_exc()
    return tools


def build_libero_tool_registry(env: Any, enable_perception: bool) -> ToolRegistry:
    """Privileged ground-truth control tools for LIBERO-PRO tasks.

    No camera/perception-service tools wired in yet (unlike Robosuite's
    factory above) -- LIBERO's camera setup (``agentview``, different
    intrinsics/extrinsics plumbing, see ``envs/simulators/libero.py``'s
    ``get_observation``) needs its own ``tools.libero.camera`` module this
    first pass doesn't include. ``enable_perception`` is accepted (for a
    uniform ``tool_registry_factory`` call signature) but currently a no-op;
    best-effort like the Robosuite side once camera tools exist here too.
    """
    from tools.libero.privileged import build_libero_privileged_tool_registry

    del enable_perception
    return build_libero_privileged_tool_registry(env)


def build_tool_registry(env: Any, enable_perception: bool) -> ToolRegistry:
    """Platform-dispatching convenience factory: picks
    :func:`build_libero_tool_registry` for a LIBERO env, otherwise
    :func:`build_robosuite_tool_registry` -- so a caller that doesn't want
    to hardcode one platform (e.g. a CLI script driven by ``TaskSpec.platform``)
    doesn't have to import both ``envs.simulators.libero`` and Robosuite's
    env classes just to branch on ``isinstance``.
    """
    if type(env).__module__.startswith("envs.simulators.libero"):
        return build_libero_tool_registry(env, enable_perception)
    return build_robosuite_tool_registry(env, enable_perception)


__all__ = ["build_robosuite_tool_registry", "build_libero_tool_registry", "build_tool_registry"]
