"""LLM configuration shared by every agent (Executor, Evolver, analysis).

Defaults to the real ARK (Volcengine) ``glm-5.2`` endpoint already used
elsewhere in this workspace (see ``cap-x/run-llm-server.sh``), since the
whole point of this project's validation run is to demonstrate self-
improvement with a *real* model rather than a scripted mock (see
``selfcap/REPORT.md`` section 7 for why the prior project flagged this as
important future work). Set ``EVOCAP_MODEL=mock`` to force the deterministic
offline mock instead (fast, no network, used for pipeline smoke tests).
"""

from __future__ import annotations

import os
from dataclasses import dataclass


def _load_env_file() -> None:
    """Load KEY=VALUE pairs from the nearest ``.env`` file (searched upward
    from this module) into ``os.environ``. Real environment variables always
    take precedence over values defined in the file."""
    d = os.path.dirname(os.path.abspath(__file__))
    while True:
        path = os.path.join(d, ".env")
        if os.path.exists(path):
            with open(path) as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    key, _, value = line.partition("=")
                    os.environ.setdefault(key.strip(), value.strip().strip("'\""))
            return
        parent = os.path.dirname(d)
        if parent == d:
            return
        d = parent


_load_env_file()


@dataclass
class LLMConfig:
    model: str = os.environ.get("EVOCAP_MODEL", "glm-5.2")
    server_url: str = os.environ.get(
        "EVOCAP_SERVER_URL", "https://ark.cn-beijing.volces.com/api/coding/v3/chat/completions"
    )
    api_key: str | None = os.environ.get("EVOCAP_API_KEY")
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

    @property
    def is_mock(self) -> bool:
        return self.model == "mock"


__all__ = ["LLMConfig"]
