"""SelfCapOrchestrator: the self-improving generate -> execute -> reflect loop.

Ties together the three agents from the project brief and this project's
EvolveR-inspired experience lifecycle:

    for each (iteration, task):
        1. retrieve skill docs (selfcap.skills.SkillLibrary) and experience
           principles (selfcap.experience.ExperienceManager) relevant to the
           task
        2. ExecutorAgent generates code using the task prompt + API docs +
           that retrieved context
        3. run the code in the environment (selfcap.envs, copied from cap-x)
        4. on failure, SummarizerAgent.debug_fix proposes a correction, and
           the trial is retried (bounded number of attempts) against a
           freshly-reset environment with the same seed
        5. SummarizerAgent.distill_experience turns the resolved trajectory
           into a guiding/cautionary principle (stored + retrievable for
           future tasks)
        6. on success, SummarizerAgent.abstract_skill checks whether the
           code re-implements something worth promoting into the shared
           skill library

This is intentionally a much simpler loop than cap-x's own
``selfcap.envs.trial._run_single_trial`` (no VLM visual feedback, no
ensembles, no video) since the privileged control API this project targets
already has ground-truth state; see README for the comparison and how to
run cap-x's own richer loop against the same copied environments/APIs for a
side-by-side baseline.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from selfcap.agents.base import AgentModelConfig
from selfcap.agents.executor import ExecutorAgent
from selfcap.agents.summarizer import SummarizerAgent
from selfcap.benchmark.env_factory import build_env
from selfcap.experience.manager import ExperienceManager
from selfcap.llm.mock import MockContext
from selfcap.skills.library import SkillLibrary

# Per-task hints for the offline MockLLM (see selfcap.llm.mock). Not needed
# when running with a real model, which reads the task goal from the prompt
# text like any other LLM would.
MOCK_TASK_HINTS: dict[str, dict[str, Any]] = {
    "cube_lift": {"primary_object": "red cube", "goal_kind": "lift"},
    "cube_stack": {"primary_object": "red cube", "secondary_object": "green cube", "goal_kind": "stack"},
    # "primary" = starts on the bottom, must end up on top; "secondary" =
    # starts on top, moved aside first then becomes the new base -- see
    # envs/tasks/franka/franka_cube_restack.py's PROMPT/ORACLE_CODE.
    "cube_restack": {"primary_object": "red cube", "secondary_object": "green cube", "goal_kind": "restack"},
}


@dataclass
class TrialRecord:
    iteration: int
    task_name: str
    success: bool
    reward: float
    num_attempts: int
    error: str | None
    code: str
    skill_proposed: str | None = None
    skill_promoted: bool = False
    principle_ids_used: list[str] = field(default_factory=list)

    @property
    def first_attempt_success(self) -> bool:
        """Whether the *initial* ExecutorAgent generation succeeded with no
        SummarizerAgent.debug_fix round needed.

        Final ``success`` alone is a poor signal of self-improvement here:
        ``debug_fix`` reliably corrects the mock's bugs within
        ``max_debug_attempts``, so final success rate saturates near 100%
        quickly regardless of how good the retrieved skill/experience
        context is. Whether the *first* attempt (the one actually
        influenced by accumulated skills/principles) succeeds is the more
        meaningful measure of self-improvement across iterations.
        """
        return self.success and self.num_attempts == 1


class SelfCapOrchestrator:
    def __init__(
        self,
        *,
        model_config: AgentModelConfig | None = None,
        skill_library_path: str | Path = ".selfcap_skills.json",
        experience_path: str | Path = ".selfcap_experience.json",
        max_debug_attempts: int = 2,
        min_skill_occurrences: int = 2,
    ) -> None:
        self.model_config = model_config or AgentModelConfig()
        self.executor = ExecutorAgent(self.model_config)
        self.summarizer = SummarizerAgent(self.model_config)
        self.skill_library = SkillLibrary(path=skill_library_path)
        self.experience_manager = ExperienceManager(path=experience_path)
        self.max_debug_attempts = max_debug_attempts
        self.min_skill_occurrences = min_skill_occurrences
        self.records: list[TrialRecord] = []

    # ------------------------------------------------------------------
    def run_trial(self, *, task_name: str, iteration: int, seed: int) -> TrialRecord:
        env = build_env(task_name)
        api_docs = "\n".join(api.combined_doc() for api in env._apis.values())  # noqa: SLF001
        skill_docs = self.skill_library.get_skill_docs()
        experience_text, principle_ids = self.experience_manager.get_context_text(
            query_text=env.prompt or task_name, top_k=4
        )

        hints = MOCK_TASK_HINTS.get(task_name, {})
        mock_context = MockContext(task_name=task_name, seed=seed, **hints) if self.model_config.is_mock else None

        obs, info = env.reset(seed=seed)
        task_prompt = info.get("task_prompt") or env.prompt or task_name

        gen = self.executor.generate_code(
            task_name=task_name,
            task_prompt=task_prompt,
            api_docs=api_docs,
            skill_docs=skill_docs,
            experience_text=experience_text,
            mock_context=mock_context,
        )
        code = gen.code

        attempts = 0
        success = False
        reward = 0.0
        error: str | None = None

        while True:
            attempts += 1
            obs, reward, terminated, truncated, info = env.step(code)
            reward = float(reward)
            task_completed = bool(info.get("task_completed", False))
            sandbox_ok = info.get("sandbox_rc", 1) == 0
            success = sandbox_ok and task_completed
            error = info.get("stderr") or (None if task_completed else f"Task not completed (reward={reward:.3f}).")

            if success or attempts > self.max_debug_attempts:
                break

            # Fresh, identically-seeded reset so the debug attempt is judged
            # on the same initial condition as the original attempt.
            env.reset(seed=seed)
            if mock_context is not None:
                mock_context.attempt = attempts
            dbg = self.summarizer.debug_fix(
                task_name=task_name,
                task_prompt=task_prompt,
                api_docs=api_docs,
                failing_code=code,
                error_feedback=error or "",
                skill_docs=skill_docs,
                experience_text=experience_text,
                mock_context=mock_context,
            )
            code = dbg.code

        traj = self.experience_manager.add_trajectory(
            task_name=task_name, code=code, success=success, reward=reward, error=error
        )
        self.experience_manager.record_retrieval_outcome(principle_ids, success=success)
        self.summarizer.distill_experience(
            task_name=task_name,
            task_prompt=task_prompt,
            code=code,
            success=success,
            error=error,
            trajectory_id=traj.trajectory_id,
            experience_manager=self.experience_manager,
        )

        skill_name = None
        skill_promoted = False
        if success:
            abstraction = self.summarizer.abstract_skill(
                task_name=task_name,
                code=code,
                skill_library=self.skill_library,
                min_occurrences=self.min_skill_occurrences,
            )
            skill_name = abstraction.skill_name
            skill_promoted = abstraction.promoted

        return TrialRecord(
            iteration=iteration,
            task_name=task_name,
            success=success,
            reward=reward,
            num_attempts=attempts,
            error=error,
            code=code,
            skill_proposed=skill_name,
            skill_promoted=skill_promoted,
            principle_ids_used=principle_ids,
        )

    # ------------------------------------------------------------------
    def run(
        self,
        *,
        task_names: list[str],
        iterations: int,
        seed_offset: int = 0,
        output_dir: str | Path | None = None,
        verbose: bool = True,
    ) -> list[TrialRecord]:
        output_dir = Path(output_dir) if output_dir else None
        if output_dir:
            output_dir.mkdir(parents=True, exist_ok=True)

        for it in range(iterations):
            for task_name in task_names:
                seed = seed_offset + it
                record = self.run_trial(task_name=task_name, iteration=it, seed=seed)
                self.records.append(record)
                if verbose:
                    status = "OK" if record.success else "FAIL"
                    print(
                        f"[iter {it:02d}] {task_name:12s} {status:4s} "
                        f"reward={record.reward:.3f} attempts={record.num_attempts} "
                        f"skill={record.skill_proposed} promoted={record.skill_promoted}"
                    )
            self.skill_library.save()
            self.experience_manager.save()

        if output_dir:
            self._save_report(output_dir)
        return self.records

    # ------------------------------------------------------------------
    def _save_report(self, output_dir: Path) -> None:
        report = {
            "generated_at": time.time(),
            "model_config": {
                "model": self.model_config.model,
                "is_mock": self.model_config.is_mock,
            },
            "trials": [{**asdict(r), "first_attempt_success": r.first_attempt_success} for r in self.records],
            "skill_library_summary": self.skill_library.summary(),
            "experience_summary": self.experience_manager.summary(),
        }
        (output_dir / "report.json").write_text(json.dumps(report, indent=2))

    def summary_table(self) -> str:
        """Per-task, per-iteration outcome -- used to visualize self-improvement.

        ``1st`` = succeeded on the first attempt (no debug round needed);
        ``dbg`` = succeeded, but only after >=1 SummarizerAgent.debug_fix
        round; ``FAIL`` = still failing after ``max_debug_attempts`` rounds.
        """
        tasks = sorted({r.task_name for r in self.records})
        iterations = sorted({r.iteration for r in self.records})
        lines = ["task".ljust(14) + "".join(f"it{i:02d} " for i in iterations)]
        for t in tasks:
            row = t.ljust(14)
            for i in iterations:
                matches = [r for r in self.records if r.task_name == t and r.iteration == i]
                if not matches:
                    row += "?    "
                elif matches[0].first_attempt_success:
                    row += "1st  "
                elif matches[0].success:
                    row += "dbg  "
                else:
                    row += "FAIL "
            lines.append(row)
        return "\n".join(lines)


__all__ = ["SelfCapOrchestrator", "TrialRecord", "MOCK_TASK_HINTS"]
