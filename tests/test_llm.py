"""The OpenRouter client retries with a minimal reasoning budget when an endpoint cannot switch reasoning off."""
import json

import math_verifier.llm as L


class Resp:
    def __init__(self, status, body):
        self.status_code, self._body = status, body

    def json(self):
        return self._body


def test_mandatory_reasoning_is_retried_with_a_budget(monkeypatch):
    sent = []

    def post(url, headers, json, timeout):
        sent.append(json)
        if json["reasoning"] == {"enabled": False}:
            return Resp(400, {"error": {"message": "Reasoning is mandatory for this endpoint and cannot be disabled."}})
        return Resp(200, {"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}],
                          "usage": {"prompt_tokens": 5, "completion_tokens": 40, "cost": 0.01}})
    import httpx
    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    text, meta = L.complete("anthropic/claude-opus-5.5", "s", "u", max_tokens=600, temperature=0.0)
    assert text == "OK" and meta["cost_usd"] == 0.01 and "required" in meta["reasoning"]
    assert len(sent) == 2 and sent[1]["reasoning"] == {"max_tokens": 1024}
    assert sent[1]["max_tokens"] == 600 + 1024 and "temperature" not in sent[1]


def test_other_400s_are_not_retried(monkeypatch):
    sent = []

    def post(url, headers, json, timeout):
        sent.append(json)
        return Resp(400, {"error": {"message": "bad model"}})
    import httpx
    import pytest
    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    with pytest.raises(RuntimeError):
        L.complete("x/y", "s", "u", max_tokens=10)
    assert len(sent) == 1
