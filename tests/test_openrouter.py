import json

import pytest
import yaml

from evocap.llm import LLMRouter, openrouter


@pytest.fixture
def provider(tmp_path):
    path = tmp_path / "provider.yaml"
    path.write_text(yaml.safe_dump({"providers": [{
        "name": "openrouter",
        "models": ["openai/test"],
        "base_url": openrouter.BASE_URL,
        "keys": ["private-test-value"],
        "service_tiers": {"openai/test": ["flex"]},
        "model_limits": {"openai/test": {"max_output_tokens": 512}},
    }]}))
    return path


def test_flex_route_and_sanitized_log(provider, tmp_path, monkeypatch):
    config = openrouter.openrouter_config("openai/test", "flex", tmp_path, path=provider)
    assert "private-test-value" not in repr(config)
    calls = []

    class Response:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {"service_tier": "flex", "model": config.model, "usage": {"total_tokens": 7},
                    "choices": [{"message": {"content": "answer"}, "finish_reason": "stop"}]}

    def post(url, **kwargs):
        assert url == "https://openrouter.ai/api/v1/chat/completions"
        assert not kwargs["allow_redirects"]
        assert kwargs["headers"]["Authorization"] == "Bearer private-test-value"
        calls.append(kwargs["json"])
        return Response()

    monkeypatch.setattr(openrouter, "_post_no_proxy", post)
    for limit in (128000, 100):
        answer = LLMRouter(config).complete([{"role": "user", "content": "test prompt"}], max_tokens=limit)
        assert answer == "answer"
    assert [call["max_tokens"] for call in calls] == [512, 100]
    assert calls[0]["service_tier"] == "flex"
    assert calls[0]["provider"] == {"only": ["openai/flex"], "allow_fallbacks": False}
    log = (tmp_path / "usage.jsonl").read_text()
    assert all(v not in log for v in ("private-test-value", "test prompt", "answer"))
    assert json.loads(log.splitlines()[0])["usage"]["total_tokens"] == 7


@pytest.mark.parametrize("response", [
    {"model": "openai/test", "service_tier": "default"},
    {"model": "openai/other", "service_tier": "flex"},
    {"model": "openai/test"},
])
def test_reject_unconfirmed_route(provider, tmp_path, response, monkeypatch):
    from unittest.mock import Mock

    config = openrouter.openrouter_config("openai/test", "flex", tmp_path, path=provider)
    reply = Mock(status_code=200)
    reply.json.return_value = response
    monkeypatch.setattr(openrouter, "_post_no_proxy", Mock(return_value=reply))
    with pytest.raises(RuntimeError, match="did not confirm"):
        LLMRouter(config).complete([])
    assert not config.usage_log.exists()


def test_no_implicit_tier_or_endpoint_substitution(provider, tmp_path):
    with pytest.raises(ValueError):
        openrouter.openrouter_config("openai/test", "default", tmp_path, path=provider)
    provider.write_text(provider.read_text().replace("openrouter.ai", "example.invalid"))
    with pytest.raises(ValueError):
        openrouter.openrouter_config("openai/test", "flex", tmp_path, path=provider)
