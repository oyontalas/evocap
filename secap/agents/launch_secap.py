"""SeCAP self-improving multi-agent launch point.

Usage::

    uv run --no-sync --active secap/agents/launch_secap.py \\
        --config-path env_configs/cube_stack/franka_robosuite_cube_stack.yaml

This entry point uses the :class:`SeCAPOrchestrator` to run the self-improving
code-as-policy loop:

1. The ExecutorAgent generates code to solve the task.
2. The code is executed in the environment sandbox.
3. The SummarizerAgent debugs failed code or extracts skills from successful code.
4. Over multiple trials, the skill library grows, enabling better code generation.

Options::

    --config-path        Path to YAML environment config (required)
    --server-url         LLM server URL (default: Volcengine Ark)
    --model              Model name (default: glm-5.2)
    --temperature        Sampling temperature (default: 1.0)
    --max-tokens         Max generation tokens (default: 20480)
    --trials             Number of trials (default: from YAML)
    --output-dir         Output directory (default: from YAML)
    --max-turns          Max multi-turn iterations per trial (default: 10)
    --skill-library-path Path to skill library JSON (default: .secap_skills.json)
    --min-occurrences    Min occurrences for skill promotion (default: 2)
    --no-self-improvement  Disable the SummarizerAgent feedback loop
    --debug              Enable debug logging
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import tyro

os.environ.setdefault("MUJOCO_GL", "egl")


@dataclass
class SeCAPArgs:
    """Command-line arguments for SeCAP self-improving evaluation."""

    config_path: str
    """Path to the YAML configuration file defining the environment and task."""

    server_url: str = "https://ark.cn-beijing.volces.com/api/coding/v3/chat/completions"
    """URL of the model server's chat completions endpoint."""

    model: str = "glm-5.2"
    """Name of the model to query. Default: glm-5.2 (Volcengine)."""

    temperature: float = 1.0
    """Sampling temperature for code generation."""

    max_tokens: int = 2048 * 10
    """Maximum number of tokens to generate."""

    reasoning_effort: str = "medium"
    """Effort level for reasoning models. Options: minimal, low, medium, high."""

    api_key: str | None = None
    """Optional API key override. Ark requests use ARK_API_KEY by default."""

    trials: int | None = None
    """Number of trials to run. Overrides YAML config."""

    output_dir: str | None = None
    """Directory to save trial outputs."""

    max_turns: int = 10
    """Maximum multi-turn iterations per trial."""

    skill_library_path: str = ".secap_skills.json"
    """Path to the skill library JSON file."""

    min_occurrences: int = 2
    """Minimum occurrences for auto-promotion of skills."""

    enable_self_improvement: bool = True
    """Whether to run the SummarizerAgent after each trial."""

    debug: bool = False
    """Enable debug logging."""

    num_workers: int = 1
    """Number of parallel workers (currently only sequential is supported)."""


def main(args: SeCAPArgs) -> None:
    """Run the SeCAP self-improving multi-agent loop."""
    from secap.agents.executor import ExecutorAgent
    from secap.agents.summarizer import SummarizerAgent
    from secap.agents.orchestrator import SeCAPOrchestrator
    from secap.envs.configs.instantiate import instantiate
    from secap.envs.configs.loader import DictLoader
    from secap.envs.runner import _start_api_servers, _stop_api_servers
    from secap.llm.client import ModelQueryArgs
    from secap.skills.library import SkillLibrary
    from secap.utils.launch_utils import _load_config

    start_time = time.time()

    # Load config
    # Create a temporary LaunchArgs for config loading compatibility
    from secap.envs.launch import LaunchArgs
    launch_args = LaunchArgs(config_path=args.config_path)
    launch_args.server_url = args.server_url
    launch_args.model = args.model
    launch_args.temperature = args.temperature
    launch_args.max_tokens = args.max_tokens
    launch_args.reasoning_effort = args.reasoning_effort
    launch_args.api_key = args.api_key
    launch_args.total_trials = args.trials
    launch_args.output_dir = args.output_dir
    launch_args.debug = args.debug

    env_factory, config, api_servers = _load_config(launch_args)

    # Start API servers
    server_procs = _start_api_servers(api_servers)

    try:
        # Build the environment
        env = instantiate(env_factory)

        # Determine output directory
        output_dir = config.get("output_dir", "./outputs/secap_run")
        if args.output_dir:
            output_dir = args.output_dir
        os.makedirs(output_dir, exist_ok=True)

        # Determine number of trials
        num_trials = args.trials if args.trials is not None else config.get("total_trials", 10)

        # Build LLM query args
        query_args = ModelQueryArgs(
            model=args.model,
            server_url=args.server_url,
            api_key=args.api_key,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            reasoning_effort=args.reasoning_effort,
            debug=args.debug,
        )

        # Initialize skill library
        skill_library = SkillLibrary(path=args.skill_library_path)
        print(f"Skill library loaded: {len(skill_library.skills)} skills, "
              f"{sum(1 for s in skill_library.skills.values() if s.promoted)} promoted")

        # Initialize agents
        executor = ExecutorAgent(
            query_args=query_args,
            skill_library=skill_library,
            max_turns=args.max_turns,
        )

        summarizer = SummarizerAgent(
            query_args=query_args,
            skill_library=skill_library,
            min_occurrences=args.min_occurrences,
            debug_enabled=args.enable_self_improvement,
            extract_enabled=args.enable_self_improvement,
        )

        # Initialize orchestrator
        orchestrator = SeCAPOrchestrator(
            executor=executor,
            summarizer=summarizer,
            skill_library=skill_library,
            max_turns_per_trial=args.max_turns,
            enable_self_improvement=args.enable_self_improvement,
        )

        # Run the batch
        print(f"\n{'=' * 80}")
        print(f"SeCAP Self-Improving Code-as-Policy")
        print(f"  Config: {args.config_path}")
        print(f"  Model:  {args.model}")
        print(f"  Trials: {num_trials}")
        print(f"  Max turns per trial: {args.max_turns}")
        print(f"  Self-improvement: {args.enable_self_improvement}")
        print(f"  Output: {output_dir}")
        print(f"{'=' * 80}\n")

        results = orchestrator.run_batch(
            env=env,
            num_trials=num_trials,
            output_dir=output_dir,
        )

        elapsed = time.time() - start_time
        print(f"\nTotal time: {elapsed:.1f}s")

    finally:
        _stop_api_servers(server_procs)


if __name__ == "__main__":
    main(tyro.cli(SeCAPArgs))
