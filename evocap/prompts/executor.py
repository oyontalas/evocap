"""Prompt assembly for :class:`evocap.executor.ExecutorAgent`."""

from __future__ import annotations

_SKILL_INSTANTIATION_REMINDER = (
    "Every skill in the skill library is a Python class already bound in "
    "your namespace under its class name (see 'Class:' in each skill's "
    "entry) -- it is NOT already instantiated. Before calling a skill, "
    "construct an instance yourself: `skill = SomeSkillClass(); skill(...)`. "
    "A skill with no 'Depends on' line takes zero constructor arguments -- "
    "its dependencies are already wired in for you, so never pass anything "
    "guessed or invented. A skill WITH a 'Depends on' line depends on "
    "another skill: construct that one first, then pass it in by the exact "
    "name shown, e.g. `dep = DepClassName(); skill = "
    "SomeSkillClass(dependency_name=dep)`."
)

MOTION_GUIDANCE = (
    "For manipulation, open before grasping and keep the sampled gripper orientation. "
    "Lift vertically before moving sideways. When setting an object down, compute "
    "the release height from its new support surface and its size. After releasing, "
    "retreat vertically before the next move. Re-observe moved objects before using "
    "them as targets, since they may shift during release."
)

CODEGEN_SYSTEM_PROMPT = (
    "You are a helpful assistant that generates Python code to directly "
    "solve a robot manipulation task. Only write executable Python code; "
    "you may include brief comments, but do not wrap prose explanations "
    "around the code, and do not use markdown code fences. "
    + _SKILL_INSTANTIATION_REMINDER
)

DEBUG_SYSTEM_PROMPT = (
    "You are a careful code reviewer and debugger for robot-manipulation "
    "Python code. Given a task, the tools/skills available, code that "
    "failed, and its error output, rewrite the code to fix the bug. Only "
    "write executable Python code; you may include brief comments, and do "
    "not use markdown code fences. " + _SKILL_INSTANTIATION_REMINDER
)


def build_codegen_messages(
    *,
    task_name: str,
    task_prompt: str,
    skill_docs: str,
    experience_text: str,
) -> list[dict]:
    sections = [
        f"### MODE: codegen\n### TASK_NAME: {task_name}",
        task_prompt.strip(),
    ]
    if skill_docs.strip():
        sections.append(skill_docs.strip())
    if experience_text.strip():
        sections.append(experience_text.strip())
    return [
        {"role": "system", "content": CODEGEN_SYSTEM_PROMPT},
        {"role": "user", "content": [{"type": "text", "text": "\n\n".join(sections)}]},
    ]


def build_debug_messages(
    *,
    task_name: str,
    task_prompt: str,
    skill_docs: str,
    failing_code: str,
    error_feedback: str,
) -> list[dict]:
    sections = [
        f"### MODE: debug_fix\n### TASK_NAME: {task_name}",
        task_prompt.strip(),
    ]
    if skill_docs.strip():
        sections.append(skill_docs.strip())
    sections.append(
        "Previous code:\n"
        f"```python\n{failing_code}\n```\n"
        f"Error:\n{error_feedback}\n"
        "Write corrected code that fixes this error."
    )
    return [
        {"role": "system", "content": DEBUG_SYSTEM_PROMPT},
        {"role": "user", "content": [{"type": "text", "text": "\n\n".join(sections)}]},
    ]


__all__ = [
    "CODEGEN_SYSTEM_PROMPT",
    "DEBUG_SYSTEM_PROMPT",
    "build_codegen_messages",
    "build_debug_messages",
]
