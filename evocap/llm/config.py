"""LLM configuration for the Executor, Evolver and offline analysis.

Set EVOCAP_MODEL=mock for deterministic offline pipeline tests.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from evocap.paths import load_env_file

load_env_file()


@dataclass
class LLMConfig:
    model: str = os.environ.get("EVOCAP_MODEL", "glm-5.2")
    server_url: str = os.environ.get(
        "EVOCAP_SERVER_URL", "https://ark.cn-beijing.volces.com/api/coding/v3/chat/completions"
    )
    api_key: str | None = field(default=os.environ.get("EVOCAP_API_KEY"), repr=False)
    temperature: float = 0.3
    # 128,000 is this Volcengine ARK endpoint's actual hard ceiling for
    # ``max_tokens`` -- confirmed empirically: requesting 131,072 (GLM-5.2's
    # own docs' documented output limit on its *direct* Z.AI API, a
    # different route that apparently allows more) gets rejected outright
    # with HTTP 400 ``InvalidParameter: max_tokens ... expected <= 128000``,
    # which (being raised from inside ``query_model``, itself called with no
    # retry -- see ``RealLLMClient``'s docstring) fails every single trial
    # instantly, not just the hard ones. Don't raise this without first
    # re-checking against the live endpoint. On a hard multi-step task, a
    # reasoning-heavy call can legitimately need most of this just for
    # ``<think>`` tokens before ever reaching the final code (see
    # ``evocap.llm.client.query_model``'s ALIYUN_MODELS branch on why
    # ``reasoning_effort`` is also explicitly sent now, which measurably
    # reduces reasoning length vs. this model's server-side default of
    # "max" whenever it's left unset).
    max_tokens: int = 128_000
    reasoning_effort: str = "medium"
    debug: bool = False
    service_tier: str | None = None
    usage_log: Path | None = None

    @property
    def is_mock(self) -> bool:
        return self.model == "mock"


__all__ = ["LLMConfig"]
