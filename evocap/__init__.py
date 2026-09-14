"""EvoCAP: a self-evolving Code-as-Policy system.

High-level plans are generated on the fly by an LLM (the Executor); a
self-evolving Evolver distills reusable low-level skills from successful
trials and governs a hierarchical skill library, whose TEXT-kind records
also carry the natural-language principles distilled from both successes
and failures. Both are fed back into future planning calls, closing a
self-improvement loop that is validated on a suite of Robosuite Franka
manipulation tasks (see the top-level ``benchmark`` package).

This package (``evocap.evocap``) is the task- and platform-agnostic core
only: nothing in here imports a simulator, a robot control API, or
perception-model code, or any hardcoded task/benchmark definitions.
Everything that does live in sibling top-level packages instead -- not
nested under an ``evocap.`` prefix, since the repository root is already
named ``evocap``:

    tools         - atomic tool registries (``ToolRegistry``), the interface
                    boundary between generated/skill code and concrete
                    control/perception backends
    envs          - Robosuite/Franka simulator environments (from cap-x/selfcap)
    integrations  - privileged + perception-based control APIs (from cap-x/selfcap)
    utils         - misc helpers reused by ``envs``/``integrations``
    serving       - standalone FastAPI launchers for perception services
    benchmark     - task registry + hand-authored preset skills for the
                    Robosuite validation benchmark
    skills        - the persistent, on-disk skill library (data, not code)

Package map of this core package itself (see each subpackage's docstring
for detail):
    core        - dependency-free shared types + interfaces (everything else
                  depends on this; this depends on nothing of EvoCAP's own)
    llm         - LLMClient implementations: real (ARK/OpenAI-compatible),
                  mock (deterministic offline), and a router between them
    prompts     - every prompt template/parser used by executor/evolver/experience
    sandbox     - isolated execution of LLM/skill-generated code
    skills      - hierarchical, governed skill library (AST dependency
                  graph, per-skill file persistence, TF-IDF dedup) -- the
                  data structure only; the on-disk skill packages themselves
                  live in the repo-level ``evocap/skills/`` above
    experience  - trajectory store + offline batch trajectory analysis
    executor    - ExecutorAgent: code generation + debug-fix
    evolver     - Evolver: skill create/modify/reject governance + verification
    agents      - SelfImprovementLoop: the runtime tying everything together
"""

from __future__ import annotations

__all__ = [
    "core",
    "llm",
    "prompts",
    "sandbox",
    "skills",
    "experience",
    "executor",
    "evolver",
    "agents",
]

__version__ = "0.1.0"
