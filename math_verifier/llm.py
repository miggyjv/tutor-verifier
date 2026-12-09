"""One way to call a chat model, whoever hosts it.

A model id with a slash ("qwen/qwen3.8-27b") goes to OpenRouter (OPENROUTER_API_KEY); anything else
("claude-haiku-5-5") goes to the Anthropic API (ANTHROPIC_API_KEY). Every call has a timeout and returns
what it cost, so a run can report price and latency next to accuracy.

Environment, OpenRouter only:
  TV_OR_PROVIDER    pin one host ("DeepInfra") so a re-run hits the same weights
  TV_OR_REASONING   "off" (default) or an effort ("low") for models that cannot switch reasoning off
"""
from __future__ import annotations
import os, re, time

OR_URL = "https://openrouter.ai/api/v1/chat/completions"
# Anthropic list prices, USD per million tokens (input, output); OpenRouter reports cost itself.
ANTHROPIC_PRICE = {"claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50)}


def is_openrouter(model: str) -> bool:
    return "/" in model


def slug(model: str) -> str:
    """File-system-safe short name: "qwen/qwen3.8-27b" -> "qwen3.8-27b"."""
    return re.sub(r"[^A-Za-z0-9.]+", "-", model.split("/")[-1])


REQUIRED_REASONING_TOKENS = 1024     # the minimum thinking budget Anthropic accepts


def complete_image(model: str, system: str, text: str, image: bytes, max_tokens: int, temperature=None,
                   mime: str = "image/png"):
    """complete() with an image after the text (OpenRouter models only: ids with a slash)."""
    import base64
    if not is_openrouter(model):
        raise ValueError("Image inputs go through OpenRouter: use a model id with a slash.")
    content = [{"type": "text", "text": text},
               {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{base64.b64encode(image).decode()}"}}]
    return complete(model, system, content, max_tokens, temperature=temperature)


def complete(model: str, system: str, user: str, max_tokens: int, client=None,
             temperature: float | None = None) -> tuple[str, dict]:
    """Returns (visible text, meta). meta: provider, stop_reason, input_tokens, output_tokens,
    reasoning_tokens, cost_usd (None if unknown), latency_s. Raises RuntimeError when no text comes back."""
    t0 = time.time()
    call = _openrouter if is_openrouter(model) else _anthropic
    text, meta = call(model, system, user, max_tokens, client, temperature)
    meta["latency_s"] = round(time.time() - t0, 2)
    return text, meta


def _anthropic(model, system, user, max_tokens, client, temperature=None):
    import anthropic
    client = client or anthropic.Anthropic(timeout=300, max_retries=2)
    params = {"model": model, "max_tokens": max_tokens, "system": system,
              "messages": [{"role": "user", "content": user}]}
    if temperature is not None:
        params["temperature"] = temperature
    try:
        r = client.messages.create(**params)
    except anthropic.APIError as exc:
        raise RuntimeError(f"Anthropic request failed for {model}: {type(exc).__name__}") from exc
    text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text").strip()
    if not text:
        raise RuntimeError(f"Anthropic gave no text from {model}")
    price = ANTHROPIC_PRICE.get(model)
    cost = (r.usage.input_tokens * price[0] + r.usage.output_tokens * price[1]) / 1e6 if price else None
    return text, {"provider": "Anthropic", "reasoning": "model default", "stop_reason": r.stop_reason,
                  "input_tokens": r.usage.input_tokens, "output_tokens": r.usage.output_tokens,
                  "reasoning_tokens": None, "cost_usd": cost}


def _openrouter(model, system, user, max_tokens, client, temperature=None):
    import httpx
    provider = os.environ.get("TV_OR_PROVIDER")
    reasoning = os.environ.get("TV_OR_REASONING", "off")
    body = {"model": model, "max_tokens": max_tokens,
            "reasoning": {"enabled": False} if reasoning == "off" else {"effort": reasoning},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    if temperature is not None:
        body["temperature"] = temperature
    if provider:
        body["provider"] = {"order": [provider], "allow_fallbacks": False}
    headers = {"Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"]}
    last, forced = "no attempt", False
    for attempt in range(5):
        if attempt:
            time.sleep(3 * attempt)
        try:
            r = httpx.post(OR_URL, headers=headers, json=body, timeout=240)
            d = r.json()
        except Exception as e:  # network error, timeout, non-JSON body
            last = f"{type(e).__name__}: {e}"
            continue
        if r.status_code != 200 or "error" in d or not d.get("choices"):
            last = f"HTTP {r.status_code}: {str(d.get('error', d))[:200]}"
            if r.status_code == 400 and "reasoning is mandatory" in last.lower() and not forced:
                # some endpoints (e.g. Anthropic's Opus models) cannot switch reasoning off: give them the smallest
                # budget they accept, room for the answer on top, and the provider's default temperature
                forced, reasoning = True, f"required ({REQUIRED_REASONING_TOKENS}-token budget)"
                body["reasoning"] = {"max_tokens": REQUIRED_REASONING_TOKENS}
                body["max_tokens"] = max_tokens + REQUIRED_REASONING_TOKENS
                body.pop("temperature", None)
                continue
            if r.status_code in (400, 401, 402, 403, 404):
                break  # the request or the account is wrong; retrying will not help
            continue
        ch = d["choices"][0]
        text = re.sub(r"<think>.*?</think>", "", ch["message"].get("content") or "", flags=re.S).strip()
        if not text:
            last = f"empty reply (finish_reason={ch.get('finish_reason')})"
            continue
        u = d.get("usage") or {}
        return text, {"provider": d.get("provider"), "reasoning": reasoning, "stop_reason": ch.get("finish_reason"),
                      "input_tokens": u.get("prompt_tokens"), "output_tokens": u.get("completion_tokens"),
                      "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                      "cost_usd": u.get("cost")}
    raise RuntimeError(f"OpenRouter gave no text from {model}: {last}")
