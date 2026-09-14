"""Robosuite/MuJoCo-specific atomic tool registries."""

from tools.robosuite.camera import build_camera_tool_registry
from tools.robosuite.privileged import build_privileged_tool_registry

__all__ = ["build_privileged_tool_registry", "build_camera_tool_registry"]
