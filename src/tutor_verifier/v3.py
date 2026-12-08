"""v3 decision rule: answer with Confirm or Correct whenever the readings allow it, ask only when they do not.

    from tutor_verifier.v3 import verify_v3
    out = verify_v3(problem, answer_key, steps)       # same fields as answer_key_judge.verify, plus:
    out["backing"]         why a correction can be trusted: "number check" | "tested repair or slip" |
                           "model only" | "4 of 5 readings" (None when there is no correction)
    out["extra_readings"]  True when the first 3 readings did not settle it and 2 more were taken

The rule (frozen on 2026-12-06 from StepVerify-calibrate and half of ProcessBench, before scoring on the test sets)
  1. Take 3 readings.
       all 3 find no wrong step                                           -> NO_ERROR
       2 of 3 find none AND the student's final number equals the key's   -> NO_ERROR
       all 3 name the same step                                           -> HAS_ERROR, step confirmed
  2. Anything else: take 2 more readings (5 in total).
       at least 4 of 5 name the same step                                 -> HAS_ERROR, step confirmed
       at least 4 of 5 find no wrong step                                 -> NO_ERROR
       otherwise                                                          -> NOT_SURE (ask about the most-named step)

The controller is unchanged: NO_ERROR -> Confirm, HAS_ERROR with step_confirmed -> Correct, otherwise Clarify.
The code checks (number check, tested repair, calculation slip) no longer decide anything; they label a correction
so the tutor can word a code-backed one firmly and a model-only one more softly.
"""
from __future__ import annotations
import re, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from .answer_key_judge import number_check_step, read_once
from .code_check import close, code_check, last_number
from .stepverify import evidence_lines

MODEL = "qwen/qwen3.8-27b"
FIRST, MORE = 3, 2


def top_step(votes):
    said = [v for v in votes if isinstance(v, int)]
    return Counter(said).most_common(1)[0] if said else (None, 0)


def first_pass(votes, answer_matches_key: bool):
    """Decide from the first 3 readings. Returns a decision dict, or None when 2 more readings are needed."""
    n = len(votes); clean = sum(v is None for v in votes); top, count = top_step(votes)
    if n and clean == n:
        return {"verdict": "NO_ERROR", "first_error_step": None, "step_confirmed": False, "confidence": 1.0}
    if n == FIRST and clean == FIRST - 1 and answer_matches_key:
        return {"verdict": "NO_ERROR", "first_error_step": None, "step_confirmed": False, "confidence": clean / n}
    if n and count == n:
        return {"verdict": "HAS_ERROR", "first_error_step": top, "step_confirmed": True, "confidence": 1.0}
    return None


def second_pass(votes):
    """Decide from all 5 readings."""
    n = len(votes); clean = sum(v is None for v in votes); top, count = top_step(votes)
    if count >= 4:
        return {"verdict": "HAS_ERROR", "first_error_step": top, "step_confirmed": True, "confidence": count / n}
    if clean >= 4:
        return {"verdict": "NO_ERROR", "first_error_step": None, "step_confirmed": False, "confidence": clean / n}
    return {"verdict": "NOT_SURE", "first_error_step": top, "step_confirmed": False,
            "confidence": max(clean, count) / n if n else 0.0}


def answer_matches(steps: list[str], answer_key: str) -> bool:
    """Does the last number the student wrote equal the last number in the answer key?"""
    a, b = last_number(" ".join(steps)), last_number(answer_key)
    return a is not None and b is not None and close(a, b)


def _readings(n, problem, answer_key, steps, model, variant):
    one = lambda _: read_once(problem, answer_key, steps, model, variant, 0.7)
    with ThreadPoolExecutor(max_workers=n) as pool:
        runs = list(pool.map(one, range(n)))
    for wait in (5, 20, 60):      # an empty reply is a failed API call, not a doubtful reading: redo it
        failed = [i for i, r in enumerate(runs) if r[2] == ""]
        if not failed:
            break
        time.sleep(wait)
        for i in failed:
            runs[i] = one(i)
    return runs


def _reason(replies, step):
    c = Counter(m.group(2).strip()[:200] for rep in replies
                for m in re.finditer(r"Step (\d+):\s*WRONG\s*-?\s*(.*)", rep) if int(m.group(1)) == step)
    return c.most_common(1)[0][0] if c else ""


def verify_v3(problem: str, answer_key: str, steps: list[str], model: str = MODEL, variant: str = "key",
              tag: bool = True) -> dict:
    """tag=False skips the model-backed code check (cheaper); corrections the number check does not back are then
    labelled "model only"."""
    runs = _readings(FIRST, problem, answer_key, steps, model, variant)
    out = first_pass([r[0] for r in runs], answer_matches(steps, answer_key))
    extra = out is None
    if extra:
        runs += _readings(MORE, problem, answer_key, steps, model, variant)
        out = second_pass([r[0] for r in runs])
    votes, replies = [r[0] for r in runs], [r[2] for r in runs]
    check = number_check_step(problem, answer_key, steps)
    cost = sum((r[1].get("cost_usd") or 0) for r in runs)
    backing, cc = None, None
    if out["step_confirmed"]:
        top = out["first_error_step"]
        if extra:
            backing = "4 of 5 readings"
        elif check == top:
            backing = "number check"
        else:
            backing = "model only"
            if tag:
                cc = code_check(problem, answer_key, steps, top, _reason(replies, top))
                cost += cc["cost_usd"]
                if cc["backed"]:
                    backing = "tested repair or slip"
    out.update(votes=votes, number_check_step=check, backing=backing, extra_readings=extra, code_check=cc,
               model=model, variant=variant, cost_usd=cost,
               evidence=evidence_lines({"problem": problem, "reference": answer_key, "steps": steps}),
               latency_s=max((r[1].get("latency_s") or 0) for r in runs), replies=replies,
               rambled=[bool(r[1].get("rambled")) for r in runs],
               api_failures=[r[1].get("error") for r in runs if r[2] == ""])
    return out
