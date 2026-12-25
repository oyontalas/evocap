"""Self-Evolving Code-as-Policy multi-agent framework.

This module implements the core agent framework for SeCAP:

- **ExecutorAgent**: Generates Python code to solve robot manipulation tasks.
  It has access to the environment's perception and control APIs, as well as
  the skill library maintained by the SummarizerAgent.

- **SummarizerAgent**: Improves and abstracts code:
  1. Debugs failing code by analyzing errors and suggesting fixes.
  2. Extracts reusable skills from successful code, abstracting repeated
     patterns into callable functions that are added to the skill library.

- **SeCAPOrchestrator**: Coordinates the multi-agent self-improvement loop,
  tying together the ExecutorAgent and SummarizerAgent into a self-improving
  code-as-policy system.

The agents share a common base class and LLM client infrastructure inherited
from CaP-X.
"""

from __future__ import annotations

from secap.agents.base_agent import AgentResponse, BaseAgent
from secap.agents.executor import ExecutorAgent
from secap.agents.summarizer import SummarizerAgent
from secap.agents.orchestrator import SeCAPOrchestrator, TrialResult

__all__ = [
    "BaseAgent",
    "AgentResponse",
    "ExecutorAgent",
    "SummarizerAgent",
    "SeCAPOrchestrator",
    "TrialResult",
]
