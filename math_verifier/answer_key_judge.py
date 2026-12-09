"""The math verifier: a model reads the problem, the answer key and the student's steps several times, and
names the first wrong step or says there is none. It can also say NOT_SURE.

    from math_verifier.answer_key_judge import verify
    out = verify(problem, answer_key, steps)          # steps: list[str], already split
    out["verdict"]            "NO_ERROR" | "HAS_ERROR" | "NOT_SURE"
    out["first_error_step"]   1-based step number, or None
    out["step_confirmed"]     True when the step is safe to point at; False means "ask about it"
    out["confidence"]         0..1, the share of readings behind the verdict
    out["evidence"]           plain sentences from the no-model answer-key check
    out["votes"]              each reading's step number (None = no error, "?" = unreadable reply)

Confidence is agreement between repeated readings, not the model's own stated certainty: small models'
stated certainty is close to random. See decide() for the rules and RULES for the cutoffs.
"""
from __future__ import annotations
import json, re, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from .llm import complete
from .number_check import evidence_lines, reference_flags

DEFAULT_MODEL = "qwen/qwen3.5-9b"

SYSTEM = """You are a math tutor checking a student's written solution, one step at a time.

You are given the problem, an answer key (one correct solution), and the student's numbered steps.
Find the FIRST step where the student goes wrong, or decide that no step is wrong.

What counts as wrong: the step uses the wrong quantity or the wrong operation for this problem, misreads
what the problem says, computes something incorrectly, or states an answer that is not what was asked.

What does not count as wrong:
- a correct method that differs from the answer key, a different order of steps, or two key steps merged
  into one. The answer key shows one correct way, not the only way;
- wording, units left off, or rounding that does not change the result;
- a step that only restates the problem or defines a variable, unless what it says contradicts the problem;
- a later step that is wrong only because it carries forward an earlier wrong number. Name the earlier step.

Write one short line per step, in order: "Step n: OK" or "Step n: WRONG - reason". Keep the reason under
25 words. Stop at the first wrong step: write nothing about later steps and do not go back over earlier
lines. Then finish with exactly one line of JSON and nothing after it:
{"first_error_step": n}      when step n is the first wrong step
{"first_error_step": null}   when no step is wrong"""

SYSTEM_NO_KEY = SYSTEM.replace(", an answer key (one correct solution), and", " and").replace(
    "- a correct method that differs from the answer key, a different order of steps, or two key steps merged\n"
    "  into one. The answer key shows one correct way, not the only way;",
    "- an unusual but valid method, or several small steps merged into one;")

SYSTEM_QUOTE = SYSTEM.replace(
    '{"first_error_step": n}      when step n is the first wrong step',
    '{"first_error_step": n, "wrong_words": "..."}   when step n is the first wrong step. "wrong_words" copies,\n'
    '   character for character, the shortest part of step n that is wrong (the sentence or calculation, not\n'
    '   the whole step)')

# Use "key" with verify(). "key+evidence" shows the model the number check as a hint, and then the number check
# can no longer confirm the model's step independently: on ProcessBench the 9B model's false corrections on
# correct solutions rose from 3 to 10 of 183 with the hint. "nokey" exists only as a comparison.
VARIANTS = ("key", "key+evidence", "nokey", "key+quote")   # key+quote: also name the wrong words


def build_prompt(problem: str, answer_key: str, steps: list[str], variant: str = "key") -> tuple[str, str]:
    numbered = "\n".join(f"Step {n}: {s}" for n, s in enumerate(steps, 1))
    parts = [f"PROBLEM\n{problem.strip()}"]
    if variant != "nokey":
        parts.append(f"ANSWER KEY\n{answer_key.strip()}")
    parts.append(f"STUDENT'S STEPS\n{numbered}")
    if variant == "key+evidence":
        ev = evidence_lines({"problem": problem, "reference": answer_key, "steps": steps})
        if ev:
            parts.append("AUTOMATIC NUMBER CHECK (a hint only: it is wrong about one time in five, and a valid "
                         "different method also triggers it)\n" + "\n".join(ev))
    system = SYSTEM_NO_KEY if variant == "nokey" else SYSTEM_QUOTE if variant == "key+quote" else SYSTEM
    return system, "\n\n".join(parts)


def _final_json(text: str):
    """The last JSON object in the reply that has a first_error_step field."""
    for m in reversed(list(re.finditer(r'\{[^{}]*"first_error_step"[^{}]*\}', text or ""))):
        try:
            obj = json.loads(m.group())
            if isinstance(obj, dict):
                return obj
        except ValueError:
            continue
    return None


def parse_quote(text: str):
    """The wrong words a key+quote reply names, or None."""
    obj = _final_json(text)
    q = obj.get("wrong_words") if obj else None
    return q.strip() if isinstance(q, str) and q.strip() else None


def quote_for(replies, votes, step):
    """The wrong words from the first reading that named the chosen step."""
    for text, vote in zip(replies, votes):
        if vote == step:
            q = parse_quote(text)
            if q:
                return q
    return None


def parse_reply(text: str, n_steps: int):
    """Step number (1-based), None for 'no error', or '?' when the reply cannot be read."""
    obj = _final_json(text)
    if obj is not None:
        v = obj.get("first_error_step")
        if v is None or (isinstance(v, str) and v.strip().lower() in ("null", "none")):
            return None
        if isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= n_steps:
            return v
        if isinstance(v, str) and v.strip().isdigit() and 1 <= int(v) <= n_steps:
            return int(v)
        return "?"
    found = re.findall(r'\{\s*"first_error_step"\s*:\s*("?\w+"?)\s*\}', text)
    if not found:
        # the reply ran out before its JSON line: fall back to the first step it marked wrong
        m = re.search(r"^\s*Step (\d+):\s*WRONG", text, flags=re.M)
        return int(m.group(1)) if m and 1 <= int(m.group(1)) <= n_steps else "?"
    value = found[-1].strip('"').lower()
    if value in ("null", "none"):
        return None
    if value.isdigit() and 1 <= int(value) <= n_steps:
        return int(value)
    return "?"


def read_once(problem, answer_key, steps, model=DEFAULT_MODEL, variant="key", temperature=None):
    system, user = build_prompt(problem, answer_key, steps, variant)
    try:
        text, meta = complete(model, system, user, max_tokens=80 * len(steps) + 700, temperature=temperature)
    except RuntimeError as e:
        return "?", {"cost_usd": 0, "latency_s": 0, "error": str(e)[:200]}, ""
    # a reply cut off by the length limit means the model kept arguing with itself: a sign of doubt
    meta["rambled"] = meta.get("stop_reason") == "length"
    return parse_reply(text, len(steps)), meta, text


RULES = {"min_no_error_votes": 0.8, "min_error_votes": 0.8, "min_step_votes": 1.0}


def number_check_step(problem: str, answer_key: str, steps: list[str]):
    """First step (1-based) whose result appears nowhere in the answer key or the problem, else None.
    TV_NUMBER_CHECK=off (hard mode) disables it: on competition problems valid intermediate results rarely appear
    in the key, so it would flag almost everything."""
    import os
    if os.environ.get("TV_NUMBER_CHECK", "on") == "off":
        return None
    flags = reference_flags({"problem": problem, "reference": answer_key, "steps": steps})
    return next((n for n, f in enumerate(flags, 1) if f), None)


def decide(votes: list, check_step, rules: dict = RULES) -> dict:
    """Turn repeated readings plus the no-model number check into one answer.

    verdict          NO_ERROR   enough readings found no wrong step
                     HAS_ERROR  enough readings found a wrong step (not necessarily the same one)
                     NOT_SURE   the readings split, or could not be read
    first_error_step the step most readings named (1-based), None when the verdict is NO_ERROR
    step_confirmed   True only when the readings agree on that step AND the number check points at the same
                     step. A tutor can point at a confirmed step; otherwise it should ask about it.
    confidence       share of readings behind the verdict
    """
    n = len(votes)
    said_error = [v for v in votes if isinstance(v, int)]
    no_error = sum(v is None for v in votes) / n
    error = len(said_error) / n
    top, top_count = Counter(said_error).most_common(1)[0] if said_error else (None, 0)
    if no_error >= rules["min_no_error_votes"]:
        return {"verdict": "NO_ERROR", "first_error_step": None, "step_confirmed": False, "confidence": no_error}
    if error >= rules["min_error_votes"]:
        confirmed = top_count / n >= rules["min_step_votes"] and check_step == top
        return {"verdict": "HAS_ERROR", "first_error_step": top, "step_confirmed": confirmed, "confidence": error}
    return {"verdict": "NOT_SURE", "first_error_step": top, "step_confirmed": False, "confidence": max(no_error, error)}


def verify(problem: str, answer_key: str, steps: list[str], model: str = DEFAULT_MODEL, variant: str = "key",
           votes: int = 5, rules: dict = RULES) -> dict:
    temperature = None if votes == 1 else 0.7
    one = lambda _: read_once(problem, answer_key, steps, model, variant, temperature)
    with ThreadPoolExecutor(max_workers=votes) as pool:
        runs = list(pool.map(one, range(votes)))
    # a reading with no reply at all is a failed API call (rate limit, timeout), not a doubtful reading: redo it
    for wait in (5, 20, 60):
        failed = [i for i, r in enumerate(runs) if r[2] == ""]
        if not failed:
            break
        time.sleep(wait)
        for i in failed:
            runs[i] = one(i)
    check = number_check_step(problem, answer_key, steps)
    out = decide([r[0] for r in runs], check, rules)
    out.update(votes=[r[0] for r in runs], number_check_step=check, model=model, variant=variant,
               evidence=evidence_lines({"problem": problem, "reference": answer_key, "steps": steps}),
               cost_usd=sum((r[1].get("cost_usd") or 0) for r in runs),
               latency_s=max((r[1].get("latency_s") or 0) for r in runs), replies=[r[2] for r in runs],
               rambled=[bool(r[1].get("rambled")) for r in runs],
               api_failures=[r[1].get("error") for r in runs if r[2] == ""])
    return out
