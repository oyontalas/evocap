"""``tools``: atomic tool implementations, kept as a separate top-level
package from the platform/task-agnostic ``evocap`` core.

``evocap.evocap`` (the core package: agents, evolver, skill library, sandbox,
LLM client, ...) never imports simulator- or hardware-specific code. Instead
it depends only on the small, generic :class:`~tools.base.ToolRegistry`
interface; concrete tool registries for a given platform (Robosuite, a real
Franka, ...) live here and are wired together by the entry-point scripts
(``evocap/scripts/*.py``), never by core library code.

Layout:
  - ``tools.base``                 -- :class:`ToolRegistry` (generic).
  - ``tools.perception_services``  -- HTTP clients for the perception
    services (SAM3, Depth Anything 3, Qwen3.5-2B captioning); these are
    platform-agnostic too (any simulator/real robot can capture an RGB image
    and hand it to the same client).
  - ``tools.robosuite.*``          -- Robosuite/MuJoCo-specific tool
    registries (privileged ground-truth control, camera capture + 3D
    back-projection).
"""

from tools.base import RegisteredTool, ToolRegistry, describe_function
from tools.perception_services import build_perception_tool_registry

__all__ = [
    "RegisteredTool",
    "ToolRegistry",
    "describe_function",
    "build_perception_tool_registry",
]
