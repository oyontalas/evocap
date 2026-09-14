"""Prompt assembly + parsing for both halves of experience distillation:

  - real-time, per-trial principle distillation (``distill_experience``) --
    one trajectory at a time, immediately after it finishes, feeding
    :meth:`~evocap.skills.library.SkillLibrary.upsert_principle`.
  - offline, batch trajectory analysis (``batch_analysis``) -- many
    trajectories at once, mining macro-level structure a single trial can't
    (see :class:`~evocap.experience.analysis.TrajectoryAnalyzer`).
"""

from __future__ import annotations

import re

from evocap.core.types import PrincipleKind

_DISTILL_TEMPLATE = """### MODE: distill_experience
### TASK_NAME: {task_name}

A trial for task "{task_name}" just {outcome}.
{extra}

Code:
```python
{code}
```

Distill ONE general, reusable natural-language principle from this trial --
something that would help a *different* attempt at this task (different
seed/object positions), not a restatement of this trial's exact numbers.
Respond in EXACTLY this format:
KIND: guiding
or
KIND: cautionary
TEXT: <one or two sentences>
"""


def build_distill_messages(*, task_name: str, code: str, success: bool, error: str | None, reward: float) -> list[dict]:
    outcome = "SUCCEEDED" if success else "FAILED"
    extra = f"Error:\n{error}" if error else f"Reward: {reward:.2f}"
    text = _DISTILL_TEMPLATE.format(task_name=task_name, outcome=outcome, extra=extra, code=code.strip())
    return [
        {"role": "system", "content": "You distill concise, generalizable lessons from single robot-manipulation trials."},
        {"role": "user", "content": [{"type": "text", "text": text}]},
    ]


_KIND_RE = re.compile(r"KIND:\s*(guiding|cautionary)", re.IGNORECASE)
_TEXT_RE = re.compile(r"TEXT:\s*(.*)", re.DOTALL)


def parse_distilled_principle(text: str) -> tuple[PrincipleKind, str]:
    kind_m = _KIND_RE.search(text)
    kind = PrincipleKind(kind_m.group(1).lower()) if kind_m else PrincipleKind.GUIDING
    text_m = _TEXT_RE.search(text)
    body = text_m.group(1).strip() if text_m else text.strip()
    return kind, body[:500]


_ANALYSIS_PROMPT_TEMPLATE = """### MODE: batch_analysis
### TASK_NAME: {task_name}

You are analyzing {n} recent trajectories for the task "{task_name}" to find
GENERALIZABLE patterns (not one-off bugs). Below are the largest recurring
clusters of outcomes, each with a representative example.

{clusters_text}

For each cluster that represents a *reusable* lesson (not noise), output one
line starting with "HYPOTHESIS:" describing either:
  (a) a generalizable coding principle other trials of this task should
      follow, or
  (b) a candidate reusable skill/function worth extracting (name + what it
      should encapsulate).
Be concise. Only propose hypotheses that plausibly generalize across seeds,
not fixes specific to one trajectory's exact numbers.
"""


def build_batch_analysis_prompt(task_name: str, clusters: list, n: int) -> list[dict]:
    parts = []
    for c in sorted(clusters, key=lambda c: -c.size)[:6]:
        parts.append(
            f"### Cluster [{c.kind}] size={c.size} signature={c.signature!r}\n"
            f"Example code:\n```python\n{c.example_code[:600]}\n```"
            + (f"\nExample error: {c.example_error[:300]}" if c.example_error else "")
        )
    text = _ANALYSIS_PROMPT_TEMPLATE.format(
        task_name=task_name, n=n, clusters_text="\n\n".join(parts) or "(no clusters)"
    )
    return [
        {"role": "system", "content": "You are a careful data analyst for a robot-manipulation code-generation system."},
        {"role": "user", "content": [{"type": "text", "text": text}]},
    ]


__all__ = ["build_distill_messages", "parse_distilled_principle", "build_batch_analysis_prompt"]
