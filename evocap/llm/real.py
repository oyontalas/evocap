"""Real LLM client, implementing :class:`evocap.core.LLMClient`.

Thin adapter over ``evocap.llm.client.query_model`` (copied from cap-x)
that converts EvoCAP's simple ``messages`` list into the ``ModelQueryArgs``
shape cap-x's client expects.

No general retry/backoff loop on API errors: this project doesn't need to
match cap-x's robustness story here, and retrying (each attempt is a full
``query_model`` round trip, tens of seconds to a few minutes for a
reasoning model) makes every trial multiply its latency for comparatively
little benefit. If the endpoint errors, that's surfaced immediately as a
failed trial.

The one deliberate exception is empty ``content``: even with
``reasoning_effort="medium"`` explicitly sent (see ``query_model``'s
ALIYUN_MODELS branch), a hard multi-step task can non-deterministically
still spend the *entire* ``max_tokens`` budget on internal ``<think>``
tokens and never reach a final answer -- confirmed empirically, this isn't
rare enough to ignore (e.g. one call out of four in a real validation run).
Since this is a transient, cheaply-detectable failure mode rather than a
real "the model tried and failed" trial outcome, and since temperature > 0
means a retry has a real chance of reasoning less and actually finishing,
one immediate same-params retry is attempted before giving up -- at most
2x latency, only ever paid in this specific pathological case, not on
every call.
"""

from __future__ import annotations

from evocap.llm.client import ModelQueryArgs, query_model
from evocap.llm.config import LLMConfig


class RealLLMClient:
    def __init__(self, config: LLMConfig | None = None) -> None:
        self.config = config or LLMConfig()

    def complete(
        self,
        messages: list[dict],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        if self.config.service_tier is not None:
            from evocap.llm.openrouter import complete

            return complete(self.config, messages, max_tokens)
        args = ModelQueryArgs(
            model=self.config.model,
            server_url=self.config.server_url,
            api_key=self.config.api_key,
            temperature=temperature if temperature is not None else self.config.temperature,
            max_tokens=max_tokens if max_tokens is not None else self.config.max_tokens,
            reasoning_effort=self.config.reasoning_effort,
            debug=self.config.debug,
        )
        # Normalize plain-string content into the {"type": "text", ...} shape
        # cap-x's client/backends expect.
        norm_messages = []
        for m in messages:
            content = m["content"]
            if isinstance(content, str):
                content = [{"type": "text", "text": content}]
            norm_messages.append({"role": m["role"], "content": content})

        content = (query_model(args, norm_messages).get("content") or "").strip()
        if not content:
            content = (query_model(args, norm_messages).get("content") or "").strip()
        return content


__all__ = ["RealLLMClient"]
