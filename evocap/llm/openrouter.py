"""Direct OpenRouter chat requests with explicit service tier selection."""

from __future__ import annotations

import json
import time
from pathlib import Path

import requests
import yaml

from evocap.llm.client import _post_no_proxy
from evocap.llm.config import LLMConfig
from evocap.paths import ROOT

BASE_URL = "https://openrouter.ai/api/v1"


def openrouter_config(model: str, tier: str, run_dir: Path, *, path: Path = ROOT / "provider.yaml") -> LLMConfig:
    """Select only the explicitly configured route. Never inherit a key from .env."""
    try:
        providers = yaml.safe_load(path.read_text(encoding="utf-8"))["providers"]
    except (yaml.YAMLError, KeyError, TypeError):
        raise ValueError("Invalid provider configuration") from None
    entry = next((p for p in providers if p["name"] == "openrouter"), None)
    if not entry or entry["base_url"].rstrip("/") != BASE_URL:
        raise ValueError("Expected an OpenRouter provider with the official API endpoint")
    if model not in entry["models"] or tier not in entry["service_tiers"].get(model, []):
        raise ValueError("Model or service tier unavailable in the OpenRouter configuration")
    keys = entry["keys"]
    if not isinstance(keys, list) or not keys or not isinstance(keys[0], str) or not keys[0].strip():
        raise ValueError("Missing OpenRouter key")
    return LLMConfig(
        model=model, server_url=BASE_URL + "/chat/completions", api_key=keys[0],
        max_tokens=int(entry["model_limits"][model]["max_output_tokens"]),
        reasoning_effort="low", service_tier=tier, usage_log=run_dir / "usage.jsonl",
    )


def complete(config: LLMConfig, messages: list[dict], max_tokens: int | None) -> str:
    """Reject unexpected models or tiers before executing any generated code."""
    payload = {
        "model": config.model,
        "service_tier": config.service_tier,
        "messages": messages,
        "reasoning": {"effort": config.reasoning_effort, "exclude": True},
        "max_tokens": min(max_tokens or config.max_tokens, config.max_tokens),
    }
    if config.service_tier == "flex":
        provider = config.model.split("/")[0]
        payload["provider"] = {"only": [f"{provider}/flex"], "allow_fallbacks": False}
    for attempt in range(3):
        try:
            response = _post_no_proxy(
                config.server_url, headers={"Authorization": f"Bearer {config.api_key}"},
                json=payload, timeout=(15, 600), allow_redirects=False,
            )
        except requests.ConnectionError:
            if attempt == 2:
                raise
        else:
            if response.status_code not in (429, 500, 502, 503, 504) or attempt == 2:
                break
        time.sleep(2 ** (attempt + 1))
    response.raise_for_status()
    body = response.json()
    if body.get("model") != config.model or body.get("service_tier") != config.service_tier:
        raise RuntimeError("OpenRouter did not confirm the requested model and service tier")
    choice = body["choices"][0]
    if config.usage_log:
        record = {k: body.get(k) for k in ("id", "model", "provider", "service_tier", "created", "usage")}
        record["finish_reason"] = choice.get("finish_reason")
        with config.usage_log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
    content = choice.get("message", {}).get("content")
    if choice.get("finish_reason") != "stop" or not isinstance(content, str) or not content.strip():
        raise RuntimeError("Incomplete OpenRouter response")
    return content.strip()
