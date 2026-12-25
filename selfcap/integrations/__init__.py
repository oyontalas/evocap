"""Registers all available perception/control APIs.

This is a direct port of cap-x's ``capx/integrations/__init__.py``, with one
change: each API class is imported defensively. cap-x's non-privileged
control APIs (``FrankaControlApi``, ``*Reduced*``, ``*Handover*``, etc.) pull
in the PyRoKi/JAX solver stack (``selfcap.integrations.motion.pyroki_snippets``)
and, transitively, vision model server clients. Those are legitimate parts of
cap-x's perception/control framework and are kept byte-for-byte, but they
should not prevent importing ``selfcap.integrations`` (and thus using the
lightweight, dependency-free ``FrankaControlPrivilegedApi``) in environments
that don't have the full jax/pyroki/vision-serving stack installed -- e.g.
this project's lean basic-experiment setup.

Any API whose import fails is simply skipped (with a printed notice), exactly
as cap-x already does for LIBERO/R1Pro. Register more by installing the
corresponding optional dependencies (see README).
"""

from .base_api import get_api, list_apis, register_api  # noqa: F401

_unavailable: list[str] = []


def _try_register(name: str, import_fn) -> None:
    try:
        factory = import_fn()
    except ImportError as exc:
        _unavailable.append(f"{name} ({exc.__class__.__name__}: {exc})")
        return
    register_api(name, factory)


# --- Franka: privileged (ground-truth state; no vision/jax deps) ----------
_try_register(
    "FrankaControlPrivilegedApi",
    lambda: __import__(
        "selfcap.integrations.franka.control_privileged", fromlist=["FrankaControlPrivilegedApi"]
    ).FrankaControlPrivilegedApi,
)
_try_register(
    "FrankaControlMultiPrivilegedApi",
    lambda: (
        lambda cls: (lambda env: cls(env, multi_turn=True))
    )(
        __import__(
            "selfcap.integrations.franka.control_privileged", fromlist=["FrankaControlPrivilegedApi"]
        ).FrankaControlPrivilegedApi
    ),
)
_try_register(
    "FrankaTwoArmLiftPrivilegedApi",
    lambda: __import__(
        "selfcap.integrations.franka.two_arm_lift_privileged", fromlist=["FrankaTwoArmLiftPrivilegedApi"]
    ).FrankaTwoArmLiftPrivilegedApi,
)
_try_register(
    "FrankaHandoverPrivilegedApi",
    lambda: __import__(
        "selfcap.integrations.franka.handover_privileged", fromlist=["FrankaHandoverPrivilegedApi"]
    ).FrankaHandoverPrivilegedApi,
)
_try_register(
    "FrankaControlNutAssemblyPrivilegedApi",
    lambda: __import__(
        "selfcap.integrations.franka.nut_assembly_privileged",
        fromlist=["FrankaControlNutAssemblyPrivilegedApi"],
    ).FrankaControlNutAssemblyPrivilegedApi,
)
_try_register(
    "FrankaControlSpillWipePrivilegedApi",
    lambda: (
        lambda cls: (lambda env: cls(env, tcp_offset=[0.0, 0.0, -0.0158]))
    )(
        __import__(
            "selfcap.integrations.franka.spill_wipe_privileged",
            fromlist=["FrankaControlSpillWipePrivilegedApi"],
        ).FrankaControlSpillWipePrivilegedApi
    ),
)

# --- Franka: vision-grounded (needs PyRoKi/JAX + vision server clients) ---
_try_register(
    "FrankaControlApi",
    lambda: (
        lambda cls: (lambda env: cls(env, use_sam3=True))
    )(__import__("selfcap.integrations.franka.control", fromlist=["FrankaControlApi"]).FrankaControlApi),
)
_try_register(
    "FrankaControlApiReduced",
    lambda: __import__(
        "selfcap.integrations.franka.control_reduced", fromlist=["FrankaControlApiReduced"]
    ).FrankaControlApiReduced,
)
_try_register(
    "FrankaControlApiReducedExampleless",
    lambda: __import__(
        "selfcap.integrations.franka.control_reduced_exampleless",
        fromlist=["FrankaControlApiReducedExampleless"],
    ).FrankaControlApiReducedExampleless,
)
_try_register(
    "FrankaControlApiReducedSkillLibrary",
    lambda: __import__(
        "selfcap.integrations.franka.control_reduced_skill_library",
        fromlist=["FrankaControlApiReducedSkillLibrary"],
    ).FrankaControlApiReducedSkillLibrary,
)
_try_register(
    "FrankaControlSpillWipeApi",
    lambda: (
        lambda cls: (lambda env: cls(env, tcp_offset=[0.0, 0.0, -0.0158], use_sam3=True))
    )(
        __import__(
            "selfcap.integrations.franka.spill_wipe", fromlist=["FrankaControlSpillWipeApi"]
        ).FrankaControlSpillWipeApi
    ),
)
_try_register(
    "FrankaControlNutAssemblyVisualApi",
    lambda: __import__(
        "selfcap.integrations.franka.nut_assembly_visual", fromlist=["FrankaControlNutAssemblyVisualApi"]
    ).FrankaControlNutAssemblyVisualApi,
)
_try_register(
    "FrankaHandoverApi",
    lambda: __import__(
        "selfcap.integrations.franka.handover", fromlist=["FrankaHandoverApi"]
    ).FrankaHandoverApi,
)
_try_register(
    "FrankaHandoverApiReduced",
    lambda: __import__(
        "selfcap.integrations.franka.handover_reduced", fromlist=["FrankaHandoverApiReduced"]
    ).FrankaHandoverApiReduced,
)
_try_register(
    "FrankaHandoverApiReducedExampleless",
    lambda: __import__(
        "selfcap.integrations.franka.handover_reduced_exampleless",
        fromlist=["FrankaHandoverApiReducedExampleless"],
    ).FrankaHandoverApiReducedExampleless,
)
_try_register(
    "FrankaTwoArmLiftApi",
    lambda: __import__(
        "selfcap.integrations.franka.two_arm_lift", fromlist=["FrankaTwoArmLiftApi"]
    ).FrankaTwoArmLiftApi,
)

# --- R1Pro / LIBERO: optional robot/benchmark integrations -----------------
_try_register(
    "R1ProControlApi",
    lambda: (
        lambda cls: (lambda env: cls(env, use_sam3=True))
    )(__import__("selfcap.integrations.r1pro.control", fromlist=["R1ProControlApi"]).R1ProControlApi),
)
_try_register(
    "FrankaLiberoPrivilegedApi",
    lambda: __import__(
        "selfcap.integrations.franka.libero_privileged", fromlist=["FrankaLiberoPrivilegedApi"]
    ).FrankaLiberoPrivilegedApi,
)
_try_register(
    "FrankaLiberoApi",
    lambda: (
        lambda cls: (lambda env: cls(env, use_sam3=True))
    )(__import__("selfcap.integrations.franka.libero", fromlist=["FrankaLiberoApi"]).FrankaLiberoApi),
)
_try_register(
    "FrankaLiberoApiReduced",
    lambda: __import__(
        "selfcap.integrations.franka.libero_reduced", fromlist=["FrankaLiberoApiReduced"]
    ).FrankaLiberoApiReduced,
)
_try_register(
    "FrankaLiberoApiReducedSkillLibrary",
    lambda: __import__(
        "selfcap.integrations.franka.libero_reduced_skill_library",
        fromlist=["FrankaLiberoApiReducedSkillLibrary"],
    ).FrankaLiberoApiReducedSkillLibrary,
)

if _unavailable:
    print(
        "[selfcap.integrations] Skipped "
        f"{len(_unavailable)} API(s) due to missing optional dependencies "
        f"(install extras to enable): {'; '.join(_unavailable)}"
    )

__all__ = ["list_apis", "register_api", "get_api"]
