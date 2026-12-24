"""Deterministic offline mock LLM, for fast dependency-free pipeline smoke
tests (``EVOCAP_MODEL=mock``).

This is *not* the model used for the scientific self-improvement run (see
``evocap.llm.real.RealLLMClient`` / the project README) -- it exists purely
so the full executor -> sandbox -> evolver -> skill-library loop can be
exercised in CI/dev with no network access and sub-second latency.

Protocol between callers and the mock: every prompt built by
``evocap.executor``/``evocap.evolver``/``evocap.experience`` embeds a
``### MODE: <mode>`` marker line (see ``evocap.prompts``); the mock switches
on that marker instead of trying to freeform-parse natural language.
Real-LLM prompts also contain this marker but a real model just treats it as
harmless context.

Kept task/platform-agnostic: this module ships no cube-task-specific
fixtures of its own (an unrecognized task name falls back to a trivial
generic template/response). Concrete, task-specific canned behavior (e.g.
the Robosuite cube-manipulation clean code templates) is injected via the
constructor -- see ``benchmark.mock_fixtures`` for the fixtures the
validation benchmark's scripts/tests actually use.
"""

from __future__ import annotations

import ast
import random
import re
from dataclasses import dataclass
from typing import Callable

_MODE_RE = re.compile(r"^### MODE:\s*(\S+)", re.MULTILINE)
_TASK_RE = re.compile(r"^### TASK_NAME:\s*(\S+)", re.MULTILINE)
_SKILL_NAME_RE = re.compile(r"^## (\S+)", re.MULTILINE)
_SUCCESSFUL_CODE_RE = re.compile(r"Successful code:\n```python\n(.*?)\n```", re.DOTALL)

# Used when no fixture template is registered for a task name -- a trivial,
# always-parses no-op rather than raising, so an un-fixture'd task still
# exercises the codegen -> sandbox -> (likely-failing) pipeline shape.
_GENERIC_FALLBACK_TEMPLATE = "pass\n"

BugMode = tuple[str, Callable[[str], str]]


def _called_names(node: ast.AST) -> set[str]:
    return {n.func.id for n in ast.walk(node) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}


def _to_pascal_case(snake_name: str) -> str:
    return "".join(part.capitalize() for part in snake_name.strip("_").split("_") if part) or "Skill"


def _function_to_skill_class(fn_code: str, fn_name: str, class_name: str, dependencies: list[str]) -> str:
    """Wrap a plain ``def fn_name(...): ...`` source segment as a
    constructor-injected skill class: every bare call to a name in
    ``dependencies`` becomes ``self.<name>(...)``, and the function itself
    becomes the class's ``__call__`` method."""
    call_method = re.sub(rf"^def {re.escape(fn_name)}\(", "def __call__(self, ", fn_code, count=1)
    call_method = re.sub(r"self, \)", "self)", call_method, count=1)
    for dep in sorted(dependencies, key=len, reverse=True):
        call_method = re.sub(rf"(?<![.\w]){re.escape(dep)}\(", f"self.{dep}(", call_method)
    indented = "\n".join(("    " + line if line.strip() else line) for line in call_method.splitlines())

    init_lines = [f"    def __init__(self, {', '.join(dependencies)}):"]
    init_lines += [f"        self.{dep} = {dep}" for dep in dependencies] or ["        pass"]
    return f"class {class_name}:\n" + "\n".join(init_lines) + "\n\n" + indented + "\n"


def _prompt_text(messages: list[dict]) -> str:
    parts = []
    for m in messages:
        c = m["content"]
        if isinstance(c, str):
            parts.append(c)
        else:
            parts.append("\n".join(x.get("text", "") for x in c if isinstance(x, dict)))
    return "\n".join(parts)


def _bug_probability(context_chars: int) -> float:
    """More retrieved skill/experience context -> lower injected-bug rate.

    This is the one knob that makes the mock's *first-attempt* success rate
    actually respond to accumulated skills/experience, so an offline smoke
    test exercises the same self-improvement signal shape a real-LLM run is
    expected to show.
    """
    return max(0.05, 0.85 - context_chars / 4000.0)


@dataclass
class MockContext:
    task_name: str
    seed: int
    attempt: int = 0
    context_chars: int = 0


class MockLLMClient:
    """Implements :class:`evocap.core.LLMClient` deterministically.

    ``clean_templates``/``bug_modes``/``canned_skill_proposals`` are
    optional, task-specific fixtures (keyed by task name) injected by the
    caller -- e.g. ``benchmark.mock_fixtures.build_mock_llm_client()``
    for the Robosuite cube-manipulation benchmark. With none supplied, every
    task falls back to a trivial generic no-op template/response, which is
    enough to exercise the pipeline's control flow but won't exhibit
    interesting success-rate behavior.
    """

    def __init__(
        self,
        *,
        clean_templates: dict[str, str] | None = None,
        bug_modes: list[BugMode] | None = None,
        canned_skill_proposals: dict[str, str] | None = None,
    ) -> None:
        self._skill_counter = 0
        self.clean_templates = dict(clean_templates or {})
        self.bug_modes = list(bug_modes or [])
        self.canned_skill_proposals = dict(canned_skill_proposals or {})

    def complete(
        self,
        messages: list[dict],
        *,
        temperature: float = 0.2,
        max_tokens: int = 4096,
        mock_context: MockContext | None = None,
    ) -> str:
        text = _prompt_text(messages)
        mode_m = _MODE_RE.search(text)
        mode = mode_m.group(1) if mode_m else "codegen"
        task_m = _TASK_RE.search(text)
        task_name = task_m.group(1) if task_m else (mock_context.task_name if mock_context else "")

        if mode == "codegen":
            return self._codegen(task_name, text, mock_context)
        if mode == "debug_fix":
            return self._clean(task_name)
        if mode == "propose_skill":
            return self._propose_skill(task_name, text)
        if mode == "skill_governance":
            return self._skill_governance(text)
        if mode == "write_skill_doc":
            return self._write_skill_doc(text)
        if mode == "distill_experience":
            return self._distill_experience(text)
        if mode == "batch_analysis":
            return self._batch_analysis(text)
        # Unknown mode: behave like codegen as a safe fallback.
        return self._codegen(task_name, text, mock_context)

    # ------------------------------------------------------------------
    def _clean(self, task_name: str) -> str:
        return self.clean_templates.get(task_name, _GENERIC_FALLBACK_TEMPLATE).strip()

    def _codegen(self, task_name: str, full_text: str, mock_context: MockContext | None) -> str:
        template = self.clean_templates.get(task_name, _GENERIC_FALLBACK_TEMPLATE)
        seed = mock_context.seed if mock_context else 0
        attempt = mock_context.attempt if mock_context else 0
        ctx_chars = mock_context.context_chars if mock_context else 0
        # Python salts hash(str) per process. A string seed keeps mock errors reproducible.
        rng = random.Random(f"{task_name}:{seed}:{attempt}")
        p_bug = _bug_probability(ctx_chars)
        if self.bug_modes and rng.random() < p_bug:
            _name, transform = rng.choice(self.bug_modes)
            return transform(template).strip()
        return template.strip()

    def _propose_skill(self, task_name: str, text: str) -> str:
        # Prefer re-exposing a function the trial code already defines
        # top-level (e.g. cube_tower's inline ``_stack``) over any injected
        # per-task canned proposal, same as a real model would just point at
        # code already in front of it -- wrapped as a constructor-injected
        # skill class, matching what a real model is asked to produce.
        m = _SUCCESSFUL_CODE_RE.search(text)
        code = m.group(1) if m else ""
        try:
            tree = ast.parse(code)
        except SyntaxError:
            tree = None
        if tree is not None:
            for node in tree.body:
                if isinstance(node, ast.FunctionDef):
                    segment = ast.get_source_segment(code, node)
                    if segment:
                        class_name = "StackOn" if node.name.strip("_") == "stack" else _to_pascal_case(node.name)
                        deps = sorted(_called_names(node))
                        class_code = _function_to_skill_class(segment, node.name, class_name, deps)
                        return f"```python\n{class_code}\n```"
        canned = self.canned_skill_proposals.get(task_name)
        if canned:
            return f"```python\n{canned.strip()}\n```"
        return "NONE"

    def _skill_governance(self, text: str) -> str:
        # If similar-skill candidates were listed, MODIFY the first one;
        # otherwise CREATE_NEW. Good enough for offline smoke testing of the
        # Evolver's control flow.
        names = _SKILL_NAME_RE.findall(text)
        if names:
            return f"DECISION: MODIFY {names[0]}\nRATIONALE: mock — reusing closest existing skill."
        return "DECISION: CREATE_NEW\nRATIONALE: mock — no sufficiently similar skill found."

    def _write_skill_doc(self, text: str) -> str:
        self._skill_counter += 1
        return (
            "PURPOSE: Reusable manipulation routine distilled from a successful trial.\n"
            "USAGE: Call with the object name strings used elsewhere in this task's prompt.\n"
            "TESTS: Re-run against the same task across >=5 seeds; must keep success_rate >= 0.6."
        )

    def _distill_experience(self, text: str) -> str:
        if "FAILED" in text or "error" in text.lower():
            return "KIND: cautionary\nTEXT: Always call open_gripper() before releasing and close_gripper() before lifting; check axis ordering when writing placement heights (index 2 is Z)."
        return "KIND: guiding\nTEXT: Compute placement height as base_pos[2] + base_extent[2] + top_extent[2] rather than a fixed offset, and retract by moving +Z after releasing."

    def _batch_analysis(self, text: str) -> str:
        return (
            "HYPOTHESIS: Failures cluster around wrong-axis placement height math; "
            "propose a `stack_on(top_name, base_name)` skill that encapsulates the "
            "extent-based height computation so individual trials stop re-deriving it.\n"
        )


__all__ = ["MockLLMClient", "MockContext"]
