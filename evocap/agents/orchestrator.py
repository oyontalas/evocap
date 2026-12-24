"""SelfImprovementLoop: the runtime that ties every subsystem together.

Deliberately task/platform-agnostic: it never imports a concrete task
registry or a concrete simulator/tool package. Callers (entry-point scripts
under ``evocap/scripts/``) inject both of those as plain callables:

  - ``task_lookup(name) -> TaskSpec``     -- e.g. ``benchmark.tasks.get_task``
  - ``tool_registry_factory(env, enable_perception) -> ToolRegistry`` --
    e.g. ``benchmark.tool_registry.build_robosuite_tool_registry``

Per-trial flow (the project's core loop: high-level plans are generated on
the fly by an LLM, and low-level atomic-tool/skill usage is continuously
fed back into subsequent calls):

  1. reset a fresh env instance for (task, seed); build the atomic-tool
     registry for *this* episode (tools bind to one env instance) via
     ``tool_registry_factory``, so every skill in ``skill_docs`` -- not
     just the control-primitive wrappers -- is actually callable, not
     merely documented.
  2. retrieve context: hierarchy-ordered skill docs + retrieved TEXT-kind
     principles for this task (both served by the same ``SkillLibrary``).
  3. Executor generates code; run it in the sandbox with every usable
     skill's *class* bound (by class name, not yet instantiated) into the
     namespace -- generated code constructs whichever skill instances it
     needs itself via constructor injection. A skill whose dependencies are
     all atomic tools needs zero arguments (the tools are auto-wired in,
     see ``SkillLibrary.inject_into_namespace``'s ``atomic_tools=``); only a
     skill that depends on *another skill* requires the LLM to construct
     and pass that dependency explicitly. The platform's raw tool
     interface is therefore never something generated code needs to know
     by name.
  4. on failure, Executor.debug_fix retries up to ``max_debug_attempts``
     times against the sandbox's captured stderr.
  5. success is ``sandbox ok AND env.task_completed()`` (a script can exit
     cleanly without ever finishing the task).
  6. record the trajectory; distill one real-time TEXT-kind principle into
     the skill library; on success, hand the trajectory to the Evolver to
     propose/govern a new-or-modified CODE skill.
  7. periodically, re-run each still-``candidate`` skill's source task a
     few more times through this same loop to accumulate the repeated-
     trial evidence :meth:`Evolver.verify_skill` needs before promoting it
     -- verification always goes through a full, real episode (fresh env +
     Executor + sandbox), never a synthetic direct call, so a skill is only
     ever promoted on the same kind of evidence that created it.
"""

from __future__ import annotations

import json
import time
import traceback
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from evocap.core.interfaces import LLMClient
from evocap.core.types import ExecResult, SkillStatus, TaskSpec, Trajectory
from evocap.evolver import Evolver, EvolverDecision
from evocap.executor import ExecutorAgent
from evocap.experience import TrajectoryStore
from evocap.llm.mock import MockContext
from evocap.prompts.experience import build_distill_messages, parse_distilled_principle
from evocap.prompts.rendering import render_messages_markdown
from evocap.sandbox import InProcessSandbox
from evocap.skills.library import SkillLibrary, default_skill_root
from tools.base import ToolRegistry

TaskLookup = Callable[[str], TaskSpec]
ToolRegistryFactory = Callable[[Any, bool], ToolRegistry]


def _result_log_fields(result: ExecResult, *, max_chars: int = 4000) -> dict[str, Any]:
    """Compact, size-bounded view of an ``ExecResult`` for
    ``executor_io.jsonl`` -- full stdout/stderr can occasionally be huge
    (e.g. a runaway print loop before a timeout), and every ``LogEvent``'s
    full payload isn't needed to know *whether* key-position logging fired
    (``result.events`` itself is still in ``Trajectory.events`` for
    non-frozen runs, via ``TrajectoryStore``)."""
    return {
        "ok": result.ok,
        "stdout": (result.stdout or "")[-max_chars:],
        "stderr": (result.stderr or "")[-max_chars:],
        "num_events": len(result.events),
    }


@dataclass
class TrialRecord:
    round_idx: int
    task_name: str
    seed: int
    success: bool
    first_attempt_success: bool
    reward: float
    num_attempts: int
    duration_s: float
    evolver_action: str | None
    evolver_skill: str | None
    skills_available: int
    error_head: str | None
    is_verification: bool = False
    video_path: str | None = None
    # A *validation* trial is a frozen, held-out-seed eval pass (see
    # ``freeze`` on ``run_trial``/``run_validation``) -- distinct from
    # ``is_verification``, which is the repeated-trial robustness check a
    # still-CANDIDATE skill goes through before promotion.
    is_validation: bool = False
    init_state_index: int | None = None
    evolver_reason: str | None = None
    verification_target: str | None = None
    target_called: bool | None = None


@dataclass
class VerificationRecord:
    round_idx: int
    skill_name: str
    trials: int
    successes: int
    status_before: str
    status_after: str


@dataclass
class LoopHistory:
    trials: list[TrialRecord] = field(default_factory=list)
    verifications: list[VerificationRecord] = field(default_factory=list)


class SelfImprovementLoop:
    def __init__(
        self,
        llm: LLMClient,
        run_dir: str | Path,
        *,
        task_lookup: TaskLookup,
        tool_registry_factory: ToolRegistryFactory,
        max_debug_attempts: int = 2,
        sandbox_timeout_s: float = 120.0,
        verify_num_trials: int = 3,
        record_video: bool = False,
        video_dir: str | Path | None = None,
        video_fps: int = 30,
        record_verification_video: bool = False,
        skill_root_base: str | Path | None = None,
        enable_perception: bool = True,
        enable_skill_io_logging: bool = True,
        planning_guidance: str = "",
    ) -> None:
        self.llm = llm
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)

        # Injected rather than imported directly, so this core runtime never
        # depends on a concrete task registry or simulator/tool package --
        # see the module docstring for the expected callable shapes.
        self.task_lookup = task_lookup
        self.tool_registry_factory = tool_registry_factory

        # Skill libraries are scoped per (platform, skill_group) and persist
        # at a *repo*-level location by default (``default_skill_root``),
        # not under ``run_dir``. ``skill_root_base`` overrides that default
        # (e.g. ``run_ablation.py`` points it at an isolated per-condition
        # copy so ablation trials never touch the shared, persistent
        # library). Libraries are created lazily per task the first time
        # ``_skills_for`` sees it, since which platform/skill_group folders
        # are even needed isn't known upfront.
        self.skill_root_base = Path(skill_root_base) if skill_root_base is not None else None
        self._skill_libs: dict[tuple[str, str], SkillLibrary] = {}

        # Raw trajectory history only, for offline batch analysis -- see
        # ``evocap.experience.analysis``. Real-time principle
        # distillation/retrieval instead lives on each task's own
        # ``SkillLibrary`` as TEXT-kind records (``upsert_principle`` /
        # ``retrieve_principles`` / ``record_principle_outcome``), since
        # principles are scoped per (platform, skill_group) exactly like
        # CODE skills are.
        self.trajectories = TrajectoryStore(self.run_dir / "trajectories.json")
        # Every Executor LLM call's exact input (messages) and raw output
        # (pre-``extract_code`` response) is appended here as it happens --
        # unconditionally, independent of ``freeze``/``is_verification``, so
        # even a pure-validation run (which never calls
        # ``TrajectoryStore.save()``) still leaves a real, inspectable
        # record of what the Executor was shown and what it produced. See
        # ``_log_executor_io``/``_current_trial_tag``.
        self._executor_io_path = self.run_dir / "executor_io.jsonl"
        self._current_trial_tag: dict[str, Any] = {}
        # In addition to ``executor_io.jsonl`` (one flat append-only log,
        # good for crash-safety but hard to skim/diff), every trial also
        # gets its own directory under ``run_dir/trials/`` with each
        # artifact as its own plain-text/py/json file -- the code that
        # actually ran, the exact skill_docs/task_prompt/experience_text
        # the Executor was shown, the raw LLM response per attempt, the
        # sandbox result per attempt, and (when ``enable_skill_io_logging``)
        # every skill call's input/output -- see ``_write_trial_artifact``.
        # ``_trial_seq`` gives each trial dir a stable, monotonically
        # increasing prefix so ordering survives even if (task, seed) ever
        # repeats (e.g. re-verification).
        self._trials_dir = self.run_dir / "trials"
        self._trial_seq = 0
        self._current_trial_dir: Path | None = None
        self.executor = ExecutorAgent(llm, io_logger=self._log_executor_io, planning_guidance=planning_guidance)
        self.evolver = Evolver(llm)
        self.sandbox = InProcessSandbox()

        self.max_debug_attempts = max_debug_attempts
        self.sandbox_timeout_s = sandbox_timeout_s
        self.verify_num_trials = verify_num_trials
        self.history = LoopHistory()
        self._verify_seed_counter = 900_000  # far from any real trial seed range

        # Video recording is opt-in: it forces the env to also stand up an
        # offscreen renderer (``enable_render=True``), which is meaningfully
        # slower per step than the camera-less privileged fast path used
        # otherwise, so we only pay for it when explicitly requested.
        self.record_video = record_video
        self.record_verification_video = record_verification_video
        self.video_dir = Path(video_dir) if video_dir is not None else self.run_dir / "videos"
        self.video_fps = video_fps
        if self.record_video:
            self.video_dir.mkdir(parents=True, exist_ok=True)

        # Perception-based skills (``segment_object``, ``localize_object_3d``,
        # ...) are only usable if their underlying atomic tools are actually
        # bound into the sandbox namespace, which needs both (a) the env's
        # offscreen renderer up (``enable_render=True``) and (b) the
        # perception tools merged into the per-episode ``ToolRegistry`` --
        # see ``tool_registry_factory``/``run_trial``. Defaults on so every
        # skill visible in ``skill_docs`` is genuinely callable, not just
        # decorative; set False to fall back to a control-only namespace
        # (e.g. for a pure-speed ablation where perception is known to be
        # unused).
        self.enable_perception = enable_perception
        # Transparent to the Executor LLM (it never sees this flag; see
        # ``evocap.core.skill_io_logging``) -- when on, every skill call
        # made by the generated code is captured as a structured event and
        # persisted to ``trial_dir/skill_io.jsonl`` (see
        # ``_write_trial_artifact``).
        self.enable_skill_io_logging = enable_skill_io_logging

    # ------------------------------------------------------------------
    def skills_for(self, task: TaskSpec) -> SkillLibrary:
        """Public accessor for the per-``(platform, skill_group)`` library a
        given task reads/writes -- used by callers (scripts, reporting) that
        need to inspect per-task skill state, not just aggregate ``run_trial``
        results."""
        return self._skills_for(task)

    def _skills_for(self, task: TaskSpec) -> SkillLibrary:
        key = (task.platform, task.skill_key())
        lib = self._skill_libs.get(key)
        if lib is None:
            root = (
                self.skill_root_base / task.platform / task.skill_key()
                if self.skill_root_base is not None
                else default_skill_root(task.platform, task.skill_key())
            )
            lib = SkillLibrary(root)
            self._skill_libs[key] = lib
        return lib

    def skills_summary(self) -> str:
        if not self._skill_libs:
            return "No skill libraries loaded yet."
        parts = []
        for (platform, group), lib in sorted(self._skill_libs.items()):
            parts.append(f"### {platform}/{group}  ({lib.root})\n{lib.summary()}")
        return "\n\n".join(parts)

    def _log_executor_io(self, record: dict[str, Any]) -> None:
        """``ExecutorAgent``'s ``io_logger`` callback: append one line to
        ``executor_io.jsonl`` per LLM call, tagged with whatever trial is
        currently running (``_current_trial_tag``, set at the top of
        ``run_trial``). Streamed (opened+appended+closed per call, not
        buffered) so a crash mid-run still leaves every call up to that
        point on disk -- this is the "at least save the Executor's
        input/output" floor a pure-validation run otherwise has nothing
        else to fall back on.

        Also mirrors the same information into ``_current_trial_dir`` as
        individual, directly-openable files (see ``_write_trial_artifact``)
        -- the jsonl is complete but not "结构化" (structured): every field
        is JSON-escaped onto one line, so the actual code/skill docs aren't
        directly readable/diffable without a script.
        """
        entry = {"t": time.time(), **self._current_trial_tag, **record}
        try:
            with open(self._executor_io_path, "a") as f:
                f.write(json.dumps(entry, default=str) + "\n")
        except Exception:  # noqa: BLE001
            traceback.print_exc()
        self._write_trial_artifact(record)

    def _write_trial_artifact(self, record: dict[str, Any]) -> None:
        trial_dir = self._current_trial_dir
        if trial_dir is None:
            return
        attempt = record.get("attempt", self._current_trial_tag.get("attempt", 0))
        mode = record.get("mode")
        try:
            if mode in ("codegen", "debug_fix"):
                (trial_dir / f"attempt{attempt}_{mode}_code.py").write_text(record.get("code", ""))
                (trial_dir / f"attempt{attempt}_{mode}_llm_response.txt").write_text(record.get("response", ""))
                messages = record.get("messages", [])
                (trial_dir / f"attempt{attempt}_{mode}_messages.json").write_text(
                    json.dumps(messages, indent=2, default=str)
                )
                # The exact final assembled prompt the Executor LLM received
                # for this attempt, rendered as one readable Markdown
                # document -- same information as the ``_messages.json``
                # above, just not JSON-escaped/split across message parts
                # (see ``evocap.prompts.rendering.render_messages_markdown``).
                (trial_dir / f"attempt{attempt}_{mode}_prompt.md").write_text(
                    render_messages_markdown(messages)
                )
            elif mode == "sandbox_result":
                fields = {k: v for k, v in record.items() if k != "mode"}
                (trial_dir / f"attempt{attempt}_sandbox_result.json").write_text(json.dumps(fields, indent=2))
        except Exception:  # noqa: BLE001
            traceback.print_exc()

    def _write_skill_io_artifact(self, trial_dir: Path, events: list) -> None:
        """Extract every ``tag == "skill_io"`` event (see
        ``evocap.skills.library._wrap_call_with_logging``) from the final
        sandbox attempt's captured events into its own
        ``trial_dir/skill_io.jsonl`` -- one skill call per line -- so a
        trial's skill usage is directly inspectable without cross-
        referencing ``executor_io.jsonl``'s ``sandbox_result`` entries
        (which only carry an event *count*, not their content)."""
        if not self.enable_skill_io_logging:
            return
        skill_events = [e for e in events if getattr(e, "tag", None) == "skill_io"]
        if not skill_events:
            return
        try:
            with open(trial_dir / "skill_io.jsonl", "a") as f:
                for e in skill_events:
                    f.write(json.dumps({"t": e.t, **e.fields}, default=str) + "\n")
        except Exception:  # noqa: BLE001
            traceback.print_exc()

    # ------------------------------------------------------------------
    def run_trial(
        self,
        task: TaskSpec,
        seed: int,
        *,
        round_idx: int = 0,
        is_verification: bool = False,
        freeze: bool = False,
        is_validation: bool = False,
        verification_target: str | None = None,
    ) -> Trajectory:
        """Run one (task, seed) episode end to end.

        ``freeze=True`` makes this a read-only evaluation of whatever
        skills/principles already exist: the Executor still gets the full
        context and the sandbox still runs normally, but neither the
        Evolver nor principle distillation run afterwards, so a validation
        pass can never itself change what it's measuring. Use
        :meth:`run_validation` rather than calling this directly for that.
        """
        recording = self.record_video and (not is_verification or self.record_verification_video)
        env = task.env_factory(seed, task.max_steps, enable_render=recording or self.enable_perception)
        try:
            return self._run_episode(
                env, task, seed, round_idx=round_idx, recording=recording,
                is_verification=is_verification, freeze=freeze, is_validation=is_validation,
                verification_target=verification_target,
            )
        finally:
            self._current_trial_dir = None
            close = getattr(env, "close", None)
            if close:
                close()

    def _run_episode(
        self, env: Any, task: TaskSpec, seed: int, *, round_idx: int,
        recording: bool, is_verification: bool, freeze: bool, is_validation: bool,
        verification_target: str | None,
    ) -> Trajectory:
        skills = self._skills_for(task)
        # Tag every Executor LLM call this trial makes (see
        # ``_log_executor_io``) with enough to reconstruct which trial it
        # belongs to in ``executor_io.jsonl`` after the fact. ``attempt`` is
        # kept up to date below (0 for the initial generate_code, then the
        # debug_fix attempt number) so both the jsonl entries and the
        # per-file artifacts in ``trial_dir`` are consistently numbered.
        self._trial_seq += 1
        self._current_trial_tag = {
            "task_name": task.name,
            "seed": seed,
            "round_idx": round_idx,
            "is_verification": is_verification,
            "is_validation": is_validation,
            "attempt": 0,
        }
        trial_dir = self._trials_dir / f"{self._trial_seq:04d}_{task.name}_seed{seed}"
        trial_dir.mkdir(parents=True, exist_ok=True)
        self._current_trial_dir = trial_dir

        _, info = env.reset(seed=seed)
        if recording:
            env.enable_video_capture(True, clear=True)
        # Prefer the registry's task-specific prompt: several of the copied
        # cap-x/selfcap env ``reset()`` implementations return the same
        # generic "primary cube on secondary cube" string in ``info``
        # regardless of the actual task (a pre-existing copy-paste leftover,
        # e.g. visible on ``cube_lift`` above -- harmless there since no
        # code path reads it, but wrong if used as the LLM-facing prompt).
        task_prompt = task.fallback_task_prompt or info.get("task_prompt") or ""
        if verification_target:
            target = skills.records[verification_target]
            task_prompt += f"\nVerify the candidate skill by using {target.class_name} to solve this task."
        log_calls = self.enable_skill_io_logging or bool(verification_target)

        # ``tools`` is bound into the sandbox namespace below for backward
        # compatibility/introspection, but its docs are never shown to the
        # Executor directly, and generated code should never need to
        # reference a raw tool by name at all: every one of these already
        # has a same-named L1 wrapper skill in ``skills`` (see
        # ``evocap/skills/<platform>/...``) whose constructor auto-fills the
        # matching tool for free (``fresh_namespace``'s ``atomic_tools=``
        # below -- see ``SkillLibrary.inject_into_namespace``), so the raw
        # platform-specific tool interface stays fully hidden behind the
        # skill abstraction -- a separate "Atomic Tools" prompt section
        # would just leak the same names/signatures back to the LLM.
        tools = self.tool_registry_factory(env, self.enable_perception)
        skills.set_atomic_tool_names(set(tools.names()))

        skill_docs = skills.get_skill_docs()
        experience_text, principle_ids = skills.retrieve_principles(task_prompt or task.name)

        # The three things that make up "what the Executor was shown" this
        # trial, each its own file, written once per trial (identical
        # across every codegen/debug_fix attempt within it, since neither
        # the skill library nor its principles change mid-trial).
        # ``task_prompt`` is plain prose (``.txt``); ``skill_docs``/
        # ``experience_text`` are actually Markdown-structured (``#``/``##``
        # headers, bullet lists -- see ``SkillLibrary.get_skill_docs``/
        # ``retrieve_principles``), so they get a ``.md`` extension instead.
        try:
            (trial_dir / "task_prompt.txt").write_text(task_prompt)
            (trial_dir / "skill_docs.md").write_text(skill_docs)
            (trial_dir / "experience_text.md").write_text(experience_text)
        except Exception:  # noqa: BLE001
            traceback.print_exc()

        def fresh_namespace() -> dict[str, Any]:
            ns: dict[str, Any] = {}
            tools.bind_into_namespace(ns)
            skills.inject_into_namespace(ns, atomic_tools=tools.as_callables())
            return ns

        mock_ctx = MockContext(
            task_name=task.name, seed=seed, attempt=0, context_chars=len(skill_docs) + len(experience_text)
        )
        start = time.time()
        # LLM calls themselves (not just the sandbox-executed code) can fail
        # outright -- read timeouts, connection resets, a 5xx that exhausted
        # ``query_model``'s own retry loop, etc (``RealLLMClient.complete``
        # is single-attempt, no retry -- see its docstring). Treat that the
        # same as a sandbox failure (empty code, the exception text as the
        # error) rather than letting it crash this whole trial/batch: one
        # flaky call shouldn't lose every other already-run trial's results
        # (``run_loop``/``run_validation`` only write history at the very
        # end of the whole batch).
        try:
            code = self.executor.generate_code(
                task_name=task.name,
                task_prompt=task_prompt,
                skill_docs=skill_docs,
                experience_text=experience_text,
                mock_context=mock_ctx,
            )
            result = self.sandbox.run(
                code, fresh_namespace(), timeout_s=self.sandbox_timeout_s, enable_skill_logging=log_calls
            )
        except Exception as exc:  # noqa: BLE001
            code = ""
            result = ExecResult(ok=False, stdout="", stderr=f"{type(exc).__name__}: {exc}")
        self._log_executor_io({"mode": "sandbox_result", "attempt": 0, **_result_log_fields(result)})

        attempts = 1
        while not result.ok and attempts <= self.max_debug_attempts:
            mock_ctx.attempt = attempts
            self._current_trial_tag["attempt"] = attempts
            error_feedback = (result.stderr or "unknown error")[-2000:]
            try:
                code = self.executor.debug_fix(
                    task_name=task.name,
                    task_prompt=task_prompt,
                    skill_docs=skill_docs,
                    failing_code=code,
                    error_feedback=error_feedback,
                    mock_context=mock_ctx,
                )
                # The debugger rewrites the whole program. Recreate its
                # starting state and controllers even if the previous run
                # consumed the simulator horizon or left an object in hand.
                env.reset(seed=seed)
                if recording:
                    env.enable_video_capture(True, clear=True)
                tools = self.tool_registry_factory(env, self.enable_perception)
                result = self.sandbox.run(
                    code,
                    fresh_namespace(),
                    timeout_s=self.sandbox_timeout_s,
                    enable_skill_logging=log_calls,
                )
            except Exception as exc:  # noqa: BLE001
                # Almost certainly the same LLM-side failure repeating; stop
                # burning debug attempts against it instead of retrying.
                result = ExecResult(ok=False, stdout="", stderr=f"{type(exc).__name__}: {exc}")
                break
            finally:
                self._log_executor_io({"mode": "sandbox_result", "attempt": attempts, **_result_log_fields(result)})
                attempts += 1

        task_done = False
        if result.ok:
            try:
                task_done = bool(env.task_completed())
            except Exception:  # noqa: BLE001
                task_done = False
        success = result.ok and task_done
        reward = 0.0
        if result.ok:
            try:
                reward = float(env.compute_reward())
            except Exception:  # noqa: BLE001
                reward = 0.0
        duration = time.time() - start

        video_path: str | None = None
        if recording:
            video_path = self._save_trial_video(
                env, task_name=task.name, round_idx=round_idx, seed=seed, success=success, is_verification=is_verification
            )

        tool_names_used = [n for n in tools.names() if n in code]
        # Generated code now references a skill by its (PascalCase)
        # class_name, not its (snake_case) record name -- e.g. it writes
        # ``LocalizeObject3D(...)``, never ``localize_object_3d(...)`` --
        # since ``SkillLibrary.inject_into_namespace`` binds the class under
        # ``class_name`` for the code to instantiate itself. Check both so a
        # skill referenced only by class name still shows up as "used".
        skill_names_used = [
            n for n, r in skills.records.items() if n in code or (r.class_name and r.class_name in code)
        ]

        traj = self.trajectories.new_trajectory(
            task_name=task.name,
            seed=seed,
            code=code,
            success=success,
            reward=reward,
            error=None if result.ok else result.stderr,
            events=result.events,
            num_attempts=attempts,
            skills_used=skill_names_used,
            tools_used=tool_names_used,
        )
        self._write_skill_io_artifact(trial_dir, result.events)

        evolver_decision: EvolverDecision | None = None
        if not freeze:
            skills.record_principle_outcome(principle_ids, success=success)

            try:
                distill_resp = self.llm.complete(
                    build_distill_messages(
                        task_name=task.name, code=code, success=success, error=traj.error, reward=reward
                    ),
                    temperature=0.3,
                    max_tokens=800,
                    mock_context=None,
                )
                kind, text = parse_distilled_principle(distill_resp)
                skills.upsert_principle(
                    text,
                    kind,
                    task_name=task.name,
                    platform=task.platform,
                    source_trajectory_id=traj.trajectory_id,
                )
            except Exception:  # noqa: BLE001
                traceback.print_exc()

            if not is_verification:
                try:
                    evolver_decision = self.evolver.review_trajectory(
                        traj, library=skills, task_prompt=task_prompt, platform=task.platform
                    )
                except Exception:  # noqa: BLE001
                    traceback.print_exc()
                    evolver_decision = EvolverDecision("skip", reason="evolver raised an exception")

            self.trajectories.save()
            skills.save()

        record = TrialRecord(
            round_idx=round_idx,
            task_name=task.name,
            seed=seed,
            success=success,
            first_attempt_success=success and attempts == 1,
            reward=reward,
            num_attempts=attempts,
            duration_s=duration,
            evolver_action=evolver_decision.action if evolver_decision else None,
            evolver_skill=evolver_decision.skill_name if evolver_decision else None,
            evolver_reason=evolver_decision.reason if evolver_decision else None,
            skills_available=len(skills.usable_skills()),
            error_head=(traj.error or "").strip().splitlines()[-1][:200] if traj.error else None,
            is_verification=is_verification,
            video_path=video_path,
            is_validation=is_validation,
            init_state_index=info.get("init_state_index"),
            verification_target=verification_target,
            target_called=any(
                e.tag == "skill_io" and e.fields.get("skill") == verification_target for e in result.events
            ) if verification_target else None,
        )
        self.history.trials.append(record)
        # One more structured file per trial: the same summary that ends up
        # in the batch-level ``history.json``, but written immediately
        # (survives a crash later in the batch) and colocated with this
        # trial's code/prompt/skill_docs files above instead of only living
        # in one aggregate list.
        try:
            (trial_dir / "meta.json").write_text(json.dumps(asdict(record), indent=2, default=str))
        except Exception:  # noqa: BLE001
            traceback.print_exc()
        return traj

    # ------------------------------------------------------------------
    def _save_trial_video(
        self,
        env: Any,
        *,
        task_name: str,
        round_idx: int,
        seed: int,
        success: bool,
        is_verification: bool,
    ) -> str | None:
        """Dump this trial's captured frames (see ``enable_video_capture``
        above) to an MP4 under ``self.video_dir``. Best-effort: a video
        encoding hiccup should never fail the trial itself."""
        try:
            frames = env.get_video_frames(clear=True)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            return None
        if not frames:
            return None
        try:
            import imageio

            tag = "verify" if is_verification else "train"
            outcome = "success" if success else "fail"
            out_path = self.video_dir / f"{task_name}_{tag}_r{round_idx}_seed{seed}_{outcome}.mp4"
            with imageio.get_writer(out_path, fps=self.video_fps, format="FFMPEG", codec="libx264") as writer:
                for frame in frames:
                    writer.append_data(np.ascontiguousarray(frame))
            return str(out_path)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            return None

    # ------------------------------------------------------------------
    def verify_pending_skills(self, round_idx: int) -> None:
        """Re-run each CANDIDATE skill's originating task a few more times
        (through the *full* Executor->sandbox pipeline, see module
        docstring) and feed the pass/fail evidence to the Evolver.

        Only considers skill libraries already touched by this loop instance
        (i.e. some task with a matching ``(platform, skill_group)`` has run
        at least one trial) -- there is nothing to verify in a library that
        was never loaded.
        """
        for lib in list(self._skill_libs.values()):
            for record in lib.usable_skills():
                if record.status != SkillStatus.CANDIDATE or not record.source_tasks or record.predefined:
                    continue
                task_name = record.source_tasks[0]
                try:
                    task = self.task_lookup(task_name)
                except KeyError:
                    continue

                def run_trial_fn(i: int, *, _task: TaskSpec = task) -> bool | None:
                    self._verify_seed_counter += 1
                    traj = self.run_trial(
                        _task, self._verify_seed_counter, round_idx=round_idx, is_verification=True,
                        freeze=True, verification_target=record.name,
                    )
                    if not self.history.trials[-1].target_called:
                        return None
                    return traj.success

                status_before = record.status.value
                attempts_before, successes_before = record.trial_attempts, record.trial_successes
                self.evolver.verify_skill(record, num_trials=self.verify_num_trials, run_trial_fn=run_trial_fn)
                self.history.verifications.append(
                    VerificationRecord(
                        round_idx=round_idx,
                        skill_name=record.name,
                        trials=record.trial_attempts - attempts_before,
                        successes=record.trial_successes - successes_before,
                        status_before=status_before,
                        status_after=record.status.value,
                    )
                )
            lib.save()

    # ------------------------------------------------------------------
    def run_loop(
        self,
        task_names: list[str],
        *,
        num_rounds: int,
        trials_per_task_per_round: int = 1,
        verify_every: int = 1,
        seed_offset: int = 0,
        on_trial: Any = None,
    ) -> LoopHistory:
        seed = seed_offset
        for round_idx in range(num_rounds):
            for task_name in task_names:
                task = self.task_lookup(task_name)
                for _ in range(trials_per_task_per_round):
                    traj = self.run_trial(task, seed, round_idx=round_idx)
                    seed += 1
                    if on_trial is not None:
                        on_trial(round_idx, task, traj)
            if verify_every and (round_idx + 1) % verify_every == 0:
                self.verify_pending_skills(round_idx)
        return self.history

    # ------------------------------------------------------------------
    def run_validation(
        self,
        task_names: list[str],
        *,
        num_seeds_per_task: int = 3,
        seed_offset: int = 500_000,
        round_idx: int = -1,
        on_trial: Any = None,
    ) -> dict[str, float]:
        """After training-set skill extraction is done, directly reuse the
        Executor on held-out validation seeds of the same task(s), with the
        skill library/principles frozen (``freeze=True`` on every trial --
        see :meth:`run_trial`) so this measures pure generalization of
        what's already been learned, without the pass itself changing what
        it's measuring.

        Returns ``{task_name: success_rate}`` plus an ``"overall"`` key.
        """
        results: dict[str, list[bool]] = {name: [] for name in task_names}
        seed = seed_offset
        for task_name in task_names:
            task = self.task_lookup(task_name)
            for _ in range(num_seeds_per_task):
                traj = self.run_trial(task, seed, round_idx=round_idx, freeze=True, is_validation=True)
                results[task_name].append(traj.success)
                seed += 1
                if on_trial is not None:
                    on_trial(task, traj)
        rates = {name: (sum(v) / len(v) if v else float("nan")) for name, v in results.items()}
        all_outcomes = [o for v in results.values() for o in v]
        rates["overall"] = sum(all_outcomes) / len(all_outcomes) if all_outcomes else float("nan")
        return rates


__all__ = ["SelfImprovementLoop", "TrialRecord", "VerificationRecord", "LoopHistory"]
