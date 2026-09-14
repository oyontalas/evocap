"""Task registry + hand-authored presets for the EvoCAP Robosuite validation
benchmark.

This is platform/task-specific code (imports ``envs.simulators.*``, hardcodes
Robosuite tool/skill names) and therefore deliberately lives *outside* the
task/platform-agnostic ``evocap.evocap`` core, as its own top-level package --
a sibling of ``tools``/``envs``/``integrations``/``utils``, not nested under
an ``evocap.`` prefix (the repository root is already named ``evocap``).
Core runtime code (``evocap.agents.orchestrator.SelfImprovementLoop``) never
imports this package directly; entry-point scripts wire the two together
(see ``evocap/scripts/*.py``).
"""

from benchmark.tasks import get_task, list_tasks
from benchmark.tool_registry import build_robosuite_tool_registry

__all__ = ["get_task", "list_tasks", "build_robosuite_tool_registry"]
