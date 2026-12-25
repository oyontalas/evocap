"""Evolver: maintains the skill library from execution outcomes.

Runs as a post-trial hook, only ever on trajectories that already succeeded
(a failed trial has nothing worth distilling into a reusable routine --
that information instead becomes a cautionary TEXT-kind principle via
``SkillLibrary.upsert_principle``). Three-step pipeline per trial:

  1. ``propose_skill``    -- is there a generalizable routine in this trial's
                             code, and if so what does it look like as a
                             constructor-injected skill class?
  2. governance           -- compare against existing similar skills and
                             decide CREATE_NEW / MODIFY <name> / REJECT,
                             using an LLM with a strict rubric, falling back
                             to CREATE_NEW whenever nothing is similar
                             enough to safely touch.
  3. ``write_skill_doc``  -- for newly-created skills only, write the
                             mandatory purpose/usage/tests header.

Any MODIFY resets the skill back to ``candidate`` status: its code just
changed, so whatever robustness evidence it had accumulated no longer
applies until :meth:`Evolver.verify_skill` re-establishes it.
"""

from __future__ import annotations

import time
import traceback
from dataclasses import dataclass, field

from evocap.core.interfaces import EvolverInterface, LLMClient, SkillLibraryInterface
from evocap.core.types import SkillDoc, SkillRecord, SkillStatus, Trajectory
from evocap.prompts.evolver import (
    build_governance_messages,
    build_propose_skill_messages,
    build_write_doc_messages,
    parse_fenced_code,
    parse_governance_decision,
    parse_skill_doc,
)
from evocap.skills.extractor import camel_to_snake, extract_skill_class


@dataclass
class EvolverDecision:
    action: str  # "skip" | "reject" | "create" | "modify"
    skill_name: str | None = None
    reason: str = ""


class Evolver(EvolverInterface):
    def __init__(
        self,
        llm: LLMClient,
        *,
        similarity_threshold: float = 0.2,
        verify_min_trials: int = 3,
        verify_success_rate: float = 0.6,
        stable_min_tasks: int = 2,
    ) -> None:
        self.llm = llm
        self.similarity_threshold = similarity_threshold
        self.verify_min_trials = verify_min_trials
        self.verify_success_rate = verify_success_rate
        self.stable_min_tasks = stable_min_tasks

    # ------------------------------------------------------------------
    def review_trajectory(
        self, trajectory: Trajectory, *, library: SkillLibraryInterface, task_prompt: str = "", platform: str = ""
    ) -> EvolverDecision:
        if not trajectory.success:
            return EvolverDecision("skip", reason="trajectory did not succeed")

        graph = getattr(library, "graph", None)
        known_names = set(graph.atomic_names if graph else ())
        known_names.update(r.name for r in library.usable_skills())
        propose_resp = self.llm.complete(
            build_propose_skill_messages(
                task_name=trajectory.task_name, task_prompt=task_prompt or trajectory.task_name, code=trajectory.code,
                dependency_names=tuple(sorted(known_names)),
            ),
            temperature=0.2,
            max_tokens=1500,
            mock_context=None,
        )
        if not propose_resp.strip() or propose_resp.strip().upper().startswith("NONE"):
            return EvolverDecision("skip", reason="LLM judged trial not generalizable")

        code = parse_fenced_code(propose_resp)
        if not code:
            return EvolverDecision("skip", reason="no candidate function proposed")

        fn = extract_skill_class(code)
        if fn is None:
            return EvolverDecision("skip", reason="proposal was not a single valid class definition")
        skill_name = camel_to_snake(fn.class_name)

        unresolved = sorted(d for d in fn.dependencies if d not in known_names)
        if unresolved:
            return EvolverDecision(
                "skip", reason=f"proposal depends on unknown name(s) {unresolved} (not an existing tool/skill)"
            )

        similar = [
            (record, score)
            for record, score in library.search_similar(f"{skill_name} {fn.docstring}", top_k=3)
            if score >= self.similarity_threshold
        ]

        if not similar:
            decision, target, rationale = "CREATE_NEW", None, "no existing skill similar enough to compare against"
            gov_resp = ""
        else:
            gov_resp = self.llm.complete(
                build_governance_messages(
                    task_name=trajectory.task_name,
                    candidate_name=skill_name,
                    candidate_purpose=fn.docstring or "(no docstring provided)",
                    candidate_code=fn.code,
                    similar=similar,
                ),
                temperature=0.1,
                max_tokens=1500,
                mock_context=None,
            )
            decision, target, rationale = parse_governance_decision(gov_resp)

        if decision == "REJECT":
            return EvolverDecision("reject", reason=rationale)

        if decision == "MODIFY" and target and library.get(target) is not None:
            existing_target = library.get(target)
            if existing_target.predefined:
                # Hand-authored atomic skills are protected from Evolver
                # rewrites -- fall back to proposing a new skill instead of
                # silently dropping a validated candidate.
                record = self._create_record(fn, skill_name, trajectory.task_name, platform)
                library.upsert(record)
                return EvolverDecision(
                    "create", skill_name=record.name,
                    reason=f"target '{target}' is a protected predefined skill; created new skill instead",
                )
            merged_code = parse_fenced_code(gov_resp) or fn.code
            record = self._modify_record(existing_target, merged_code, trajectory.task_name)
            record.platform = record.platform or platform
            library.upsert(record)
            return EvolverDecision("modify", skill_name=record.name, reason=rationale)

        # CREATE_NEW (also the fallback if MODIFY named a skill that no
        # longer exists -- never silently drop a validated proposal).
        record = self._create_record(fn, skill_name, trajectory.task_name, platform)
        library.upsert(record)
        return EvolverDecision("create", skill_name=record.name, reason=rationale or "novel candidate skill")

    def _create_record(self, fn, skill_name: str, task_name: str, platform: str = "") -> SkillRecord:
        doc_resp = self.llm.complete(
            build_write_doc_messages(task_name=task_name, code=fn.code), temperature=0.2, max_tokens=800, mock_context=None
        )
        doc = parse_skill_doc(doc_resp)
        if not doc.purpose or doc.purpose == "(no purpose given)":
            doc = SkillDoc(
                purpose=fn.docstring or f"Reusable routine distilled from a successful '{task_name}' trial.",
                usage=f"Call {skill_name}(...) with the same argument types used at the call site it was distilled from.",
                tests="Re-run via Evolver.verify_skill across several seeds before trusting in production.",
            )
        return SkillRecord(
            name=skill_name,
            code=fn.code,
            doc=doc,
            class_name=fn.class_name,
            dependencies=tuple(sorted(fn.dependencies)),
            status=SkillStatus.CANDIDATE,
            occurrences=1,
            source_tasks=(task_name,),
            platform=platform,
        )

    def _modify_record(self, existing: SkillRecord, merged_code: str, task_name: str) -> SkillRecord:
        fn = extract_skill_class(merged_code)
        code = fn.code if fn is not None else merged_code
        class_name = fn.class_name if fn is not None else existing.class_name
        deps = tuple(sorted(fn.dependencies)) if fn is not None else existing.dependencies
        source_tasks = tuple(sorted(set(existing.source_tasks) | {task_name}))
        return SkillRecord(
            name=existing.name,
            code=code,
            doc=existing.doc,
            class_name=class_name,
            dependencies=deps,
            status=SkillStatus.CANDIDATE,  # code changed -> needs re-verification
            occurrences=existing.occurrences + 1,
            source_tasks=source_tasks,
            trial_successes=0,
            trial_attempts=0,
            created_at=existing.created_at,
            updated_at=time.time(),
        )

    # ------------------------------------------------------------------
    def verify_skill(self, record: SkillRecord, *, num_trials: int, run_trial_fn) -> SkillRecord:
        """Count only trials where the candidate was invoked. None means no evidence."""
        attempts = successes = 0
        for i in range(num_trials):
            try:
                ok = run_trial_fn(i)
            except Exception:  # A broken environment provides no evidence either.
                traceback.print_exc()
                continue
            if ok is None:
                continue
            attempts += 1
            successes += int(bool(ok))
        if not attempts:
            return record
        record.trial_attempts += attempts
        record.trial_successes += successes
        record.updated_at = time.time()

        rate = record.success_rate or 0.0
        if rate >= self.verify_success_rate and record.trial_attempts >= self.verify_min_trials:
            if record.status == SkillStatus.CANDIDATE:
                record.status = SkillStatus.VERIFIED
            if record.status == SkillStatus.VERIFIED and len(set(record.source_tasks)) >= self.stable_min_tasks:
                record.status = SkillStatus.STABLE
        return record


__all__ = ["Evolver", "EvolverDecision"]
