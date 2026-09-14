"""Centralized prompt assembly + response parsing for every EvoCAP agent.

Every prompt builder lives here rather than being scattered across each
agent's own subpackage (``executor/prompts.py``, ``evolver/prompts.py``,
``experience/prompts.py`` previously) -- one place to read, compare, and
tune prompt wording across the whole system. Every prompt embeds a
``### MODE: ...`` / ``### TASK_NAME: ...`` marker pair so the offline mock
(``evocap.llm.mock``) and the real model share exactly one prompt-
construction code path; there is no separate "mock prompt" vs "real prompt".
"""

from evocap.prompts.evolver import (
    build_governance_messages,
    build_propose_skill_messages,
    build_write_doc_messages,
    parse_fenced_code,
    parse_governance_decision,
    parse_skill_doc,
)
from evocap.prompts.executor import (
    CODEGEN_SYSTEM_PROMPT,
    DEBUG_SYSTEM_PROMPT,
    build_codegen_messages,
    build_debug_messages,
)
from evocap.prompts.experience import (
    build_batch_analysis_prompt,
    build_distill_messages,
    parse_distilled_principle,
)
from evocap.prompts.rendering import render_messages_markdown

__all__ = [
    "build_governance_messages",
    "build_propose_skill_messages",
    "build_write_doc_messages",
    "parse_fenced_code",
    "parse_governance_decision",
    "parse_skill_doc",
    "CODEGEN_SYSTEM_PROMPT",
    "DEBUG_SYSTEM_PROMPT",
    "build_codegen_messages",
    "build_debug_messages",
    "build_batch_analysis_prompt",
    "build_distill_messages",
    "parse_distilled_principle",
    "render_messages_markdown",
]
