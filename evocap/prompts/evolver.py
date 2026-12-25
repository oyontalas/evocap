"""Prompt assembly + response parsing for :class:`evocap.evolver.Evolver`.

Three call types:
  - ``propose_skill``       -- does this successful trial contain a
                                sufficiently abstract, reusable routine?
  - ``skill_governance``    -- given close existing candidates, should we
                                create a new skill, modify the closest one,
                                or reject the proposal (strict rubric)?
  - ``write_skill_doc``     -- write the mandatory purpose/usage/tests
                                header for a newly-created skill.
"""

from __future__ import annotations

import re

from evocap.core.types import SkillDoc, SkillRecord

_PROPOSE_SKILL_TEMPLATE = """### MODE: propose_skill
### TASK_NAME: {task_name}

A trial for task "{task_name}" just succeeded. Task prompt:
{task_prompt}

Successful code:
```python
{code}
```

Decide whether this code contains a self-contained, GENERALIZABLE routine
(e.g. "grasp an object and place it on top of another, computing height from
bbox extents") that would help solve *other* seeds of this task or *other*
manipulation tasks -- as opposed to being fully specific to this one trial.
This should be a genuinely reusable, abstract capability -- not every small
action taken in the trial deserves to become its own skill.

If yes, output a single Python CLASS definition (```python fenced```) that:
  - has a short, descriptive PascalCase name,
  - declares every atomic tool / lower-level skill it needs as a named
    ``__init__(self, ...)`` parameter (constructor injection -- these
    parameter names must exactly match an existing atomic tool or skill
    name already available; do not invent new primitives), and stores each
    on ``self`` for use by other methods,
  - implements ``__call__(self, ...)`` taking the varying parts (object name
    strings, etc.) as parameters instead of hardcoding them, using only
    ``self.<dependency>`` calls (never a bare global name) to reach its
    dependencies,
  - has a one-line class docstring summary.
If no, output exactly: NONE
"""

_GOVERNANCE_TEMPLATE = """### MODE: skill_governance
### TASK_NAME: {task_name}

A new candidate skill was proposed:
## {candidate_name}
Purpose: {candidate_purpose}
```python
{candidate_code}
```

The most similar EXISTING skills already in the library:
{similar_block}

Apply this rubric strictly:
  1. If an existing skill already implements everything the candidate does
     (same behavior, just maybe different variable names) -> REJECT.
  2. If an existing skill could be extended with a MINIMAL, backward-
     compatible logic change (e.g. adding an optional ``__call__`` parameter,
     or an optional constructor dependency) to also cover the candidate's
     behavior WITHOUT breaking anything it already does -> MODIFY <that
     skill's name>, and output the FULL new merged class definition
     (same class name, same constructor-injection convention).
  3. Otherwise (no existing skill is close enough to safely modify without
     risking regressions) -> CREATE_NEW.

Respond with:
DECISION: CREATE_NEW
or
DECISION: MODIFY <skill_name>
```python
<full merged class definition>
```
or
DECISION: REJECT
RATIONALE: <one sentence>
"""

_WRITE_DOC_TEMPLATE = """### MODE: write_skill_doc
### TASK_NAME: {task_name}

Write the mandatory structured header for this new skill, in EXACTLY this
format (no extra commentary):
PURPOSE: <one or two sentences: what this skill does and why it exists>
USAGE: <one or two sentences: how to instantiate it (constructor deps) and call it>
EXAMPLES: <one or more concrete, doctest-style input/output lines, e.g.
    >>> skill = ClassName(dep1=..., dep2=...)
    >>> skill("red cube")
    (0.55, 0.02, -0.09)
  giving a realistic example call and its expected (possibly approximate)
  output>
TESTS: <how to verify this skill is robust beyond the examples above --
e.g. which tasks/seeds to re-run it against and what success threshold
counts as passing>

IMPORTANT about USAGE/EXAMPLES: at runtime, any constructor parameter whose
name matches a real ATOMIC TOOL (a raw, platform-specific function, e.g.
``get_object_pose``) is auto-filled for you -- omit it from the constructor
call entirely, e.g. write ``skill = ClassName()`` rather than
``skill = ClassName(get_object_pose=get_object_pose)``. Only mention/pass a
constructor parameter whose name is another SKILL (not an atomic tool) --
that dependency must be constructed and passed in explicitly, e.g.
``dep = DepClassName(); skill = ClassName(dep_name=dep)``. This keeps every
skill's own doc consistent with what the Executor LLM actually needs to
write, and never leaks a raw tool's name into the documented usage.

Skill code:
```python
{code}
```
"""


def build_propose_skill_messages(
    *, task_name: str, task_prompt: str, code: str, dependency_names: tuple[str, ...] = ()
) -> list[dict]:
    text = _PROPOSE_SKILL_TEMPLATE.format(task_name=task_name, task_prompt=task_prompt.strip(), code=code.strip())
    if dependency_names:
        text += "\nUse these exact constructor parameter names for dependencies as needed: " + ", ".join(dependency_names)
    return [
        {"role": "system", "content": "You identify reusable robot-manipulation code patterns worth turning into named skills."},
        {"role": "user", "content": [{"type": "text", "text": text}]},
    ]


def build_governance_messages(
    *, task_name: str, candidate_name: str, candidate_purpose: str, candidate_code: str,
    similar: list[tuple[SkillRecord, float]],
) -> list[dict]:
    blocks = []
    for record, score in similar:
        blocks.append(
            f"## {record.name}  (similarity={score:.2f}, level={record.level}, status={record.status.value})\n"
            f"{record.doc.purpose}\n```python\n{record.code}\n```"
        )
    text = _GOVERNANCE_TEMPLATE.format(
        task_name=task_name,
        candidate_name=candidate_name,
        candidate_purpose=candidate_purpose,
        candidate_code=candidate_code.strip(),
        similar_block="\n\n".join(blocks) if blocks else "(none found)",
    )
    return [
        {"role": "system", "content": "You are a strict code-reuse reviewer maintaining a hierarchical skill library."},
        {"role": "user", "content": [{"type": "text", "text": text}]},
    ]


def build_write_doc_messages(*, task_name: str, code: str) -> list[dict]:
    text = _WRITE_DOC_TEMPLATE.format(task_name=task_name, code=code.strip())
    return [
        {"role": "system", "content": "You write concise, precise documentation headers for reusable code skills."},
        {"role": "user", "content": [{"type": "text", "text": text}]},
    ]


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

_FENCE_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)
_DECISION_RE = re.compile(r"DECISION:\s*(CREATE_NEW|MODIFY|REJECT)\s*(\S+)?", re.IGNORECASE)


def parse_fenced_code(text: str) -> str | None:
    m = _FENCE_RE.findall(text)
    return m[-1].strip() if m else None


def parse_governance_decision(text: str) -> tuple[str, str | None, str]:
    m = _DECISION_RE.search(text)
    if not m:
        return "REJECT", None, "unparseable governance response"
    decision = m.group(1).upper()
    target = m.group(2) if decision == "MODIFY" else None
    return decision, target, text


def parse_skill_doc(text: str) -> SkillDoc:
    def _field(tag: str) -> str:
        pattern = re.compile(rf"{tag}:\s*(.*?)(?=\n[A-Z]+:|\Z)", re.DOTALL)
        m = pattern.search(text)
        return m.group(1).strip() if m else ""

    examples_text = _field("EXAMPLES")
    examples = (examples_text,) if examples_text else ()
    return SkillDoc(
        purpose=_field("PURPOSE") or "(no purpose given)",
        usage=_field("USAGE") or "(no usage given)",
        tests=_field("TESTS") or "(no tests given)",
        examples=examples,
    )


__all__ = [
    "build_propose_skill_messages",
    "build_governance_messages",
    "build_write_doc_messages",
    "parse_fenced_code",
    "parse_governance_decision",
    "parse_skill_doc",
]
