"""Model ids and prices from OpenRouter's public catalog, so cost estimates use current prices and a mistyped model
id fails before any money is spent.

    python -m experiments.models opus          # list catalog ids containing "opus", with prices
"""
from __future__ import annotations
import json, sys, time

from experiments.common import OUTPUTS

CATALOG = OUTPUTS / "openrouter_models.json"
DEFAULTS = {"parser": "qwen/qwen3.5-9b", "judge": "qwen/qwen3.8-27b", "opus": "anthropic/claude-opus-5.5"}


def catalog(refresh: bool = False) -> dict:
    """{model id: {"prompt": USD per token, "completion": USD per token, "name": ...}}"""
    if CATALOG.exists() and not refresh and time.time() - CATALOG.stat().st_mtime < 86400:
        return json.loads(CATALOG.read_text())
    import httpx
    d = httpx.get("https://openrouter.ai/api/v1/models", timeout=60).json()
    out = {m["id"]: {"prompt": float(m.get("pricing", {}).get("prompt") or 0),
                     "completion": float(m.get("pricing", {}).get("completion") or 0), "name": m.get("name", "")}
           for m in d.get("data", [])}
    CATALOG.parent.mkdir(parents=True, exist_ok=True)
    CATALOG.write_text(json.dumps(out, indent=0))
    return out


def require(model: str) -> dict:
    """The catalog entry for model, or exit with the closest ids."""
    cat = catalog()
    if model in cat:
        return cat[model]
    word = model.split("/")[-1].split("-")[0]
    near = sorted(m for m in cat if word.lower() in m.lower())[:15]
    raise SystemExit(f"OpenRouter has no model {model!r}. Ids containing {word!r}: {near or 'none'}. "
                     f"Pass the right one with --opus-model (or the matching --*-model option).")


def call_cost(model: str, tokens_in: int, tokens_out: int) -> float:
    p = require(model)
    return p["prompt"] * tokens_in + p["completion"] * tokens_out


if __name__ == "__main__":
    pat = sys.argv[1].lower() if len(sys.argv) > 1 else ""
    for m, p in sorted(catalog(refresh=True).items()):
        if pat in m.lower():
            print(f"{m:55s} ${p['prompt'] * 1e6:8.3f} / M in   ${p['completion'] * 1e6:8.3f} / M out")
