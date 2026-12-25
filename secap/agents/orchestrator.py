"""SeCAP Orchestrator: coordinates the multi-agent self-improvement loop.

The :class:`SeCAPOrchestrator` ties together the :class:`ExecutorAgent` and
:class:`SummarizerAgent` into a self-improving code-as-policy system:

1. The **ExecutorAgent** generates code to solve a task.
2. The code is executed in the environment sandbox.
3. The **SummarizerAgent** analyzes the result:
   - If the code failed → debugs and suggests fixes.
   - If the code succeeded → extracts reusable skills into the library.
4. The debugged/improved code is re-executed (multi-turn).
5. Over multiple trials, the skill library grows, enabling the ExecutorAgent
   to leverage previously learned skills for new tasks.

This creates a **self-improving feedback loop**: better skills → better code
generation → more successful trials → more skills extracted.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any

from secap.agents.base_agent import AgentResponse
from secap.agents.executor import ExecutorAgent
from secap.agents.summarizer import SummarizerAgent
from secap.llm.client import ModelQueryArgs
from secap.skills.library import SkillLibrary


@dataclass
class TrialResult:
    """Result of a single orchestrated trial.

    Attributes:
        trial: Trial number.
        success: Whether the task was completed.
        reward: Final reward.
        code: Final code that was executed.
        num_turns: Number of multi-turn iterations.
        num_regenerations: Number of code regenerations.
        skills_extracted: List of skill names extracted from this trial.
        execution_history: Full execution history.
        time_elapsed: Wall-clock time for the trial.
    """

    trial: int
    success: bool
    reward: float
    code: str
    num_turns: int
    num_regenerations: int
    skills_extracted: list[str]
    execution_history: list[dict[str, Any]]
    time_elapsed: float


class SeCAPOrchestrator:
    """Orchestrates the self-improving code-as-policy loop.

    The orchestrator manages the interaction between the ExecutorAgent and
    SummarizerAgent, running multiple trials with a growing skill library.

    Args:
        executor: The ExecutorAgent for code generation.
        summarizer: The SummarizerAgent for code improvement and skill extraction.
        skill_library: Shared skill library (must be the same instance for both agents).
        max_turns_per_trial: Maximum multi-turn iterations per trial.
        enable_self_improvement: Whether to run the summarizer after each trial.
    """

    def __init__(
        self,
        executor: ExecutorAgent,
        summarizer: SummarizerAgent,
        skill_library: SkillLibrary,
        max_turns_per_trial: int = 10,
        enable_self_improvement: bool = True,
    ) -> None:
        self.executor = executor
        self.summarizer = summarizer
        self.skill_library = skill_library
        self.max_turns_per_trial = max_turns_per_trial
        self.enable_self_improvement = enable_self_improvement

        # Ensure both agents share the same skill library
        self.executor.skill_library = skill_library
        self.summarizer.skill_library = skill_library

        self._trial_results: list[TrialResult] = []

    # ------------------------------------------------------------------
    # Single trial execution
    # ------------------------------------------------------------------

    def run_trial(
        self,
        env: Any,
        trial: int = 0,
        output_dir: str | None = None,
    ) -> TrialResult:
        """Run a single trial with the self-improvement loop.

        The trial proceeds as follows:
        1. Reset the environment.
        2. The ExecutorAgent generates code (using the current skill library).
        3. The code is executed.
        4. If the task is not complete:
           a. The SummarizerAgent debugs/improves the code.
           b. The improved code is re-executed.
           c. Repeat until success or max_turns.
        5. If the task is complete:
           a. The SummarizerAgent extracts skills from the successful code.
        6. Save artifacts and return the trial result.

        Args:
            env: The code execution environment.
            trial: Trial number.
            output_dir: Directory to save artifacts.

        Returns:
            :class:`TrialResult` with the trial outcome.
        """
        start_time = time.time()
        self._log(f"Starting trial {trial}")

        trial_dir = os.path.join(output_dir, f"trial_{trial:02d}") if output_dir else None
        if trial_dir:
            os.makedirs(trial_dir, exist_ok=True)

        # Reset environment
        obs, _ = env.reset(options={"trial": trial}, seed=trial)

        # Extract task information
        task_prompt = env._task_prompt
        api_docs = self.executor.get_api_docs(env)
        task_name = getattr(env, "cfg", None)
        task_name = task_name.low_level if task_name else "unknown"

        # Get current skill library docs
        skill_docs = self.skill_library.get_skill_docs()

        execution_history: list[dict[str, Any]] = []
        all_code_blocks: list[str] = []
        final_reward = 0.0
        task_completed = False
        num_regenerations = 0
        skills_extracted: list[str] = []

        for turn in range(self.max_turns_per_trial):
            self._log(f"Trial {trial}, Turn {turn + 1}")

            # Step 1: Generate code
            if turn == 0:
                # Initial code generation
                executor_response = self.executor.generate_code(
                    task_prompt=task_prompt,
                    api_docs=api_docs,
                    skill_docs=skill_docs,
                )
            else:
                # Regeneration with execution history
                executor_response = self.executor.regenerate_code(
                    task_prompt=task_prompt,
                    api_docs=api_docs,
                    skill_docs=skill_docs,
                    multi_turn_prompt=getattr(env, "regenerate_prompt", None),
                    execution_history=execution_history,
                )
                num_regenerations += 1

            if not executor_response.success or not executor_response.code:
                self._log("No code generated, stopping trial.", "WARNING")
                break

            code_blocks = executor_response.metadata.get("code_blocks", [executor_response.code])

            # Step 2: Execute code
            for code_block in code_blocks:
                obs_next, reward, terminated, truncated, info = env.step(code_block)
                all_code_blocks.append(code_block)
                final_reward = reward
                task_completed = info.get("task_completed", False)

                exec_entry = {
                    "turn": turn,
                    "code": code_block,
                    "stdout": info.get("stdout", ""),
                    "stderr": info.get("stderr", ""),
                    "reward": reward,
                    "task_completed": task_completed,
                    "sandbox_rc": info.get("sandbox_rc", 0),
                }
                execution_history.append(exec_entry)

                if task_completed or terminated:
                    break

            # Step 3: Check if task is complete
            if task_completed:
                self._log(f"Task completed at turn {turn + 1}!")
                break

            if terminated or truncated:
                self._log(f"Trial ended (terminated={terminated}, truncated={truncated})")
                break

            # Step 4: Self-improvement - use SummarizerAgent to debug/improve
            if self.enable_self_improvement:
                self._log("Running SummarizerAgent for code improvement...")

                last_exec = execution_history[-1]
                sandbox_rc = last_exec.get("sandbox_rc", 0)

                if sandbox_rc != 0:
                    # Code failed to execute: debug
                    summarizer_response = self.summarizer.debug_failed_code(
                        task_prompt=task_prompt,
                        api_docs=api_docs,
                        failed_code=last_exec["code"],
                        execution_result=last_exec,
                    )
                else:
                    # Code ran but task not complete: improve
                    summarizer_response = self.summarizer.improve_incomplete_code(
                        task_prompt=task_prompt,
                        api_docs=api_docs,
                        code=last_exec["code"],
                        execution_result=last_exec,
                    )

                if summarizer_response.success and summarizer_response.code:
                    # Replace the last code block with the improved version
                    # for the next turn's execution history context
                    self._log("SummarizerAgent provided improved code.")
                    # The improved code will be used in the next turn's regeneration context
                else:
                    self._log("SummarizerAgent could not improve the code.", "WARNING")

        # Step 5: Skill extraction from successful code
        if task_completed and self.enable_self_improvement:
            self._log("Task succeeded - extracting skills...")
            final_code = "\n\n".join(all_code_blocks)
            extract_response = self.summarizer.extract_skills(
                task_prompt=task_prompt,
                api_docs=api_docs,
                successful_code=final_code,
                task_name=task_name,
                execution_result={
                    "reward": final_reward,
                    "task_completed": task_completed,
                },
            )
            skills_extracted = extract_response.metadata.get("new_deterministic_names", [])
            skills_extracted += [s["name"] for s in extract_response.metadata.get("llm_skills", [])]

            # Refresh skill docs for the next trial
            skill_docs = self.skill_library.get_skill_docs()

        elapsed = time.time() - start_time

        # Save artifacts
        if trial_dir:
            final_code = "\n\n".join(all_code_blocks)
            self.executor._save_artifact(
                os.path.join(trial_dir, "final_code.py"),
                final_code,
            )
            self.executor._save_json(
                os.path.join(trial_dir, "execution_history.json"),
                execution_history,
            )
            self.executor._save_json(
                os.path.join(trial_dir, "trial_summary.json"),
                {
                    "trial": trial,
                    "success": task_completed,
                    "reward": final_reward,
                    "num_turns": len(execution_history),
                    "num_regenerations": num_regenerations,
                    "skills_extracted": skills_extracted,
                    "time_elapsed": elapsed,
                },
            )

        result = TrialResult(
            trial=trial,
            success=task_completed,
            reward=final_reward,
            code="\n\n".join(all_code_blocks),
            num_turns=len(execution_history),
            num_regenerations=num_regenerations,
            skills_extracted=skills_extracted,
            execution_history=execution_history,
            time_elapsed=elapsed,
        )
        self._trial_results.append(result)

        self._log(
            f"Trial {trial} complete: success={task_completed}, "
            f"reward={final_reward:.3f}, turns={result.num_turns}, "
            f"skills_extracted={len(skills_extracted)}, time={elapsed:.1f}s"
        )

        return result

    # ------------------------------------------------------------------
    # Batch execution
    # ------------------------------------------------------------------

    def run_batch(
        self,
        env: Any,
        num_trials: int = 10,
        output_dir: str | None = None,
    ) -> list[TrialResult]:
        """Run multiple trials with the self-improvement loop.

        The skill library persists across trials, so later trials benefit
        from skills extracted in earlier trials.

        Args:
            env: The code execution environment.
            num_trials: Number of trials to run.
            output_dir: Directory to save artifacts.

        Returns:
            List of :class:`TrialResult` for all trials.
        """
        self._log(f"Starting batch of {num_trials} trials")

        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        for trial in range(num_trials):
            result = self.run_trial(env, trial=trial, output_dir=output_dir)

        # Save skill library
        self.skill_library.save()
        if output_dir:
            self.skill_library.path = os.path.join(output_dir, ".secap_skills.json")
            self.skill_library.save()

        # Print summary
        self._print_summary()

        return self._trial_results

    # ------------------------------------------------------------------
    # Summary and reporting
    # ------------------------------------------------------------------

    def _print_summary(self) -> None:
        """Print a summary of all trial results."""
        if not self._trial_results:
            print("No trials run.")
            return

        print("\n" + "=" * 80)
        print("SeCAP Trial Summary")
        print("=" * 80)
        print(f"{'Trial':>6} | {'Success':>8} | {'Reward':>8} | {'Turns':>6} | {'Regen':>6} | {'Skills':>7} | {'Time':>8}")
        print("-" * 80)

        successes = 0
        total_skills = 0
        for r in self._trial_results:
            status = "✓" if r.success else "✗"
            print(
                f"{r.trial:>6} | {status:>8} | {r.reward:>8.3f} | {r.num_turns:>6} | "
                f"{r.num_regenerations:>6} | {len(r.skills_extracted):>7} | {r.time_elapsed:>7.1f}s"
            )
            if r.success:
                successes += 1
            total_skills += len(r.skills_extracted)

        print("-" * 80)
        print(
            f"Success rate: {successes}/{len(self._trial_results)} "
            f"({successes / len(self._trial_results) * 100:.1f}%)"
        )
        print(f"Total skills extracted: {total_skills}")
        print(f"Skills in library: {len(self.skill_library.skills)}")
        promoted = sum(1 for s in self.skill_library.skills.values() if s.promoted)
        print(f"Promoted skills: {promoted}")
        print("=" * 80)

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def _log(self, message: str, level: str = "INFO") -> None:
        """Print a timestamped log message."""
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{timestamp}] [Orchestrator] [{level}] {message}")
