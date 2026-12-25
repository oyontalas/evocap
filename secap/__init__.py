"""SeCAP: Self-Evolving Code-as-Policy.

This package provides:
- A Gymnasium environment that accepts code (string) as actions
- A local sandbox runner for executing code with a curated tool API
- Vision and control tool APIs (inherited from CaP-X)
- A multi-agent self-improvement framework:
  - Executor Agent: generates code to solve tasks
  - Summarizer Agent: improves failing code and abstracts reusable skills
- Rollout utilities to interface with VeRL/AgentGym-RL
- Tyro CLIs and example configs
"""

from __future__ import annotations

__all__ = [
    "agents",
    "envs",
    "serving",
    "integrations",
    "utils",
    "skills",
]

__version__ = "0.1.0"
