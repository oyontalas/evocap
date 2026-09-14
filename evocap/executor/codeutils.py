"""Robust extraction of a single Python code block from an LLM response.

Real models routinely wrap code in ```python fences despite instructions
not to; this normalizes both fenced and unfenced responses to plain source.
"""

from __future__ import annotations

import re

_FENCE_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)


def extract_code(text: str) -> str:
    text = text.strip()
    matches = _FENCE_RE.findall(text)
    if matches:
        # If multiple fences appear, the last one is usually the final
        # answer (models sometimes think out loud in earlier blocks).
        return matches[-1].strip()
    return text


__all__ = ["extract_code"]
