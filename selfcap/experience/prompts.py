"""Distillation prompts for turning trajectories into experience principles.

Adapted from EvolveR's ``evolver/experience/prompts.py`` (guiding/cautionary
summarization of a trajectory into a reusable principle), retargeted from
multi-hop QA trajectories to robot-manipulation code trajectories.
"""

DISTILL_GUIDING_PROMPT = """You just watched a robot-manipulation coding agent solve a task successfully.

Task: {task_description}

Code that succeeded:
```python
{code}
```

Write ONE short, general, reusable principle (1-2 sentences) that explains
*why* this worked, phrased so it would help on other manipulation tasks too
(not just this exact one). Do not mention this specific task by name. Do not
restate the code. Output only the principle text, nothing else.
"""

DISTILL_CAUTIONARY_PROMPT = """You just watched a robot-manipulation coding agent fail at a task.

Task: {task_description}

Code that failed:
```python
{code}
```

Error / feedback:
{error}

Write ONE short, general, reusable warning (1-2 sentences) that explains
what mistake was made and how to avoid it on other manipulation tasks too
(not just this exact one). Do not mention this specific task by name. Output
only the warning text, nothing else.
"""

MATCH_PRINCIPLE_PROMPT = """Are these two principles saying essentially the same thing (same lesson, possibly worded differently)?

Principle A: {principle_a}
Principle B: {principle_b}

Answer with only "Yes" or "No".
"""

__all__ = [
    "DISTILL_GUIDING_PROMPT",
    "DISTILL_CAUTIONARY_PROMPT",
    "MATCH_PRINCIPLE_PROMPT",
]
