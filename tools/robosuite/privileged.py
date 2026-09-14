"""Atomic tool registry backed by the (recalibrated, local-IK) privileged
Franka control API, for the robosuite/MuJoCo tasks used in this project's
validation experiments.

"Privileged" means these tools read ground-truth simulator state
(``env.get_observation()["cube_poses"]``) rather than a camera + SAM3/VLM
perception stack. The *interface* (name/signature/doc the LLM sees) is
identical either way -- see ``evocap/docs/perception_tools.md`` for how this
registry would be extended with a camera-based ``ImageCaptionTool`` /
``ObjectDetectionTool`` behind the same ``ToolRegistry`` without touching the
Executor or Evolver.
"""

from __future__ import annotations

from envs.base import BaseEnv
from integrations.franka.control_privileged import FrankaControlPrivilegedApi
from tools.base import ToolRegistry

_GET_POSE_EXAMPLE = (
    "pos, quat_wxyz, extent = get_object_pose(\"red cube\", return_bbox_extent=True)"
)
_GRASP_EXAMPLE = 'pick_pos, pick_quat = sample_grasp_pose("red cube")'
_GOTO_EXAMPLE = "goto_pose(pick_pos, pick_quat, z_approach=0.1)  # approach then descend"

_EXAMPLES: dict[str, tuple[str, ...]] = {
    "get_object_pose": (_GET_POSE_EXAMPLE,),
    "sample_grasp_pose": (_GRASP_EXAMPLE,),
    "goto_pose": (_GOTO_EXAMPLE,),
    "open_gripper": ("open_gripper()",),
    "close_gripper": ("close_gripper()",),
}


def build_privileged_tool_registry(env: BaseEnv) -> ToolRegistry:
    """Construct the atomic-tool surface for one privileged-control episode.

    Called once per episode (after ``env.reset()``) since the underlying API
    object binds to a specific low-level env instance.
    """
    api = FrankaControlPrivilegedApi(env)
    registry = ToolRegistry()
    for name, fn in api.functions().items():
        registry.register(fn, name=name, examples=_EXAMPLES.get(name, ()))
    return registry


__all__ = ["build_privileged_tool_registry"]
