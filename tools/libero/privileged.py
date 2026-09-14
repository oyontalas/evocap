"""Atomic tool registry backed by the privileged Franka control API for
LIBERO-PRO tasks (see ``benchmark.tasks``'s ``libero_*`` entries).

Same idea as ``tools.robosuite.privileged``: "privileged" means these read
ground-truth simulator state (``env._get_object_pose``/``_get_all_object_poses``)
rather than a camera + segmentation/VLM perception stack, but the tool
*names* the LLM sees are deliberately identical to Robosuite's privileged
tools where the underlying operation is the same
(``get_object_pose``/``sample_grasp_pose``/``goto_pose``/``open_gripper``/
``close_gripper``) -- this is what lets ``benchmark.presets``' L1 client-
skill code generator be reused unmodified for both platforms (see
``benchmark.presets_libero``).

Only a subset of :class:`~integrations.franka.libero_privileged.FrankaLiberoPrivilegedApi`'s
full ``functions()`` surface is registered here (skipping ``get_observation``
and ``goto_pose_interactive_cartesian``): every registered atomic tool needs
a matching L1 skill for the Executor to ever discover it (skill docs, not
raw tool docs, are what's shown to the LLM -- see
``evocap/evocap/agents/orchestrator.py``'s ``run_trial``), and those two are
either redundant with the per-object pose queries or too complex a control
API for a first LIBERO pass.
"""

from __future__ import annotations

from envs.base import BaseEnv
from integrations.franka.libero_privileged import FrankaLiberoPrivilegedApi
from tools.base import ToolRegistry

_KEEP_TOOLS = {
    "get_object_pose",
    "get_all_object_poses",
    "sample_grasp_pose",
    "goto_pose",
    "open_gripper",
    "close_gripper",
}

_GET_POSE_EXAMPLE = 'pos, quat_wxyz = get_object_pose("alphabet_soup")'
_GET_ALL_POSES_EXAMPLE = "poses = get_all_object_poses()  # {name: (pos, quat_wxyz)}"
_GRASP_EXAMPLE = 'pick_pos, pick_quat = sample_grasp_pose("alphabet_soup")'
_GOTO_EXAMPLE = "goto_pose(pick_pos, pick_quat, z_approach=0.1)  # approach then descend"

_EXAMPLES: dict[str, tuple[str, ...]] = {
    "get_object_pose": (_GET_POSE_EXAMPLE,),
    "get_all_object_poses": (_GET_ALL_POSES_EXAMPLE,),
    "sample_grasp_pose": (_GRASP_EXAMPLE,),
    "goto_pose": (_GOTO_EXAMPLE,),
    "open_gripper": ("open_gripper()",),
    "close_gripper": ("close_gripper()",),
}


def build_libero_privileged_tool_registry(env: BaseEnv) -> ToolRegistry:
    """Construct the atomic-tool surface for one privileged-control LIBERO
    episode. Called once per episode (after ``env.reset()``), same pattern
    as :func:`tools.robosuite.privileged.build_privileged_tool_registry`.
    """
    api = FrankaLiberoPrivilegedApi(env)
    registry = ToolRegistry()
    for name, fn in api.functions().items():
        if name not in _KEEP_TOOLS:
            continue
        registry.register(fn, name=name, examples=_EXAMPLES.get(name, ()))
    return registry


__all__ = ["build_libero_privileged_tool_registry"]
