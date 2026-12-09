"""One reading, nothing else: the "LLM" math stage in the ablations.

Same answer-key prompt as the math verifier, read once at temperature 0, with no repeated readings, no number check,
no code check and no final-answer shortcut. A named step is taken as the correction (backing "single reading", which
the controller words softly); no wrong step is a confirmation; an unreadable reply is NOT_SURE.
"""
from __future__ import annotations
import time
from .answer_key_judge import parse_quote, read_once
from .v3 import MODEL


def verify_single(problem: str, answer_key: str, steps: list[str], model: str = MODEL, variant: str = "key") -> dict:
    start = time.monotonic()
    vote, meta, text = read_once(problem, answer_key, steps, model, variant, 0.0)
    for wait in (5, 20):                       # an empty reply is a failed call, not a doubtful reading: redo it
        if text:
            break
        time.sleep(wait)
        vote, meta, text = read_once(problem, answer_key, steps, model, variant, 0.0)
    if vote is None:
        out = {"verdict": "NO_ERROR", "first_error_step": None, "step_confirmed": False, "confidence": 1.0}
    elif isinstance(vote, int):
        out = {"verdict": "HAS_ERROR", "first_error_step": vote, "step_confirmed": True, "confidence": 1.0,
               "backing": "single reading", "quote": parse_quote(text)}
    else:
        out = {"verdict": "NOT_SURE", "first_error_step": None, "step_confirmed": False, "confidence": 0.0}
    out.update(votes=[vote], readings=1, model=model, variant=variant, cost_usd=meta.get("cost_usd") or 0.0,
               latency_s=time.monotonic() - start, replies=[text],
               api_failures=[meta.get("error")] if not text else [])
    return out
