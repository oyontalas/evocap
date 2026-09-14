"""Human-readable rendering of already-built LLM chat messages.

Every ``build_*_messages`` function in this package returns the
OpenAI-style ``list[dict]`` structure actually sent to the LLM API --
convenient for the client, but with escaped newlines and multi-part
``content`` lists that are painful to eyeball directly in
``attempt{N}_{mode}_messages.json``. :func:`render_messages_markdown` turns
that same structure into one flowing Markdown document -- the *exact* final
assembled prompt text the LLM received, formatted for a human to actually
read (see ``SelfImprovementLoop._write_trial_artifact``, which saves this
alongside the raw JSON for every attempt).
"""

from __future__ import annotations

from typing import Any


def render_messages_markdown(messages: list[dict[str, Any]]) -> str:
    """Render one chat-completion ``messages`` list as a single Markdown
    document, one ``## <Role>`` section per message, in order.

    Handles both a plain string ``content`` (e.g. every system message here)
    and the multi-part ``content`` list every user message uses (``[{"type":
    "text", "text": ...}, ...]``) -- each text part's ``text`` is
    concatenated; any non-text part (none currently occur on the Executor's
    path, but handled defensively) is rendered as a bracketed placeholder
    rather than silently dropped or crashing.
    """
    sections = []
    for msg in messages:
        role = str(msg.get("role", "unknown"))
        content = msg.get("content", "")
        sections.append(f"## {role.capitalize()}\n\n{_render_content(content)}")
    return "\n\n---\n\n".join(sections)


def _render_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                chunks.append(str(part.get("text", "")))
            elif isinstance(part, dict):
                chunks.append(f"[non-text content part: type={part.get('type', 'unknown')}]")
            else:
                chunks.append(str(part))
        return "\n\n".join(chunks)
    return str(content)


__all__ = ["render_messages_markdown"]
