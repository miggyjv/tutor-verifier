"""Rewrite already-segmented steps so a grader can follow them, without changing what the student did.

The segmentation (the student's quoted spans) is fixed before this runs; only each step's text may change, so the
result is still a validated partition with exact offsets, and the fidelity verifier then decides whether each
rewrite may be graded. Default model: the 27B judge, temperature 0.
"""
from __future__ import annotations
import json
import re

REWRITE_SYSTEM = """You restate a student's math steps so that a grader can check each one, without changing what the
student did. You get the problem and the student's numbered steps, already split.

For each step you may:
- write out a calculation the step states the result of, using exactly the numbers and the result the student
  wrote (for "He gave away 3 of his 8, so he has 6 left" write "He gave away 3 of his 8, so he has 8 - 3 = 6 left");
- replace a pronoun or a vague reference with what it clearly refers to in the student's own text.

You must not:
- change, correct or round any number, operation, result, claim, condition or conclusion, even a wrong one: a
  student's mistake must stay exactly as written;
- add a calculation, step, reason or inference the student did not write, or drop anything the student wrote;
- move content from one step into another.

If a step needs neither change, copy it unchanged. Return JSON only, one entry per step, same ids, same order:
{"steps": [{"id": "S1", "text": "..."}, {"id": "S2", "text": "..."}]}"""


TIDY_SYSTEM = """You clean up a student's math steps that were transcribed from handwriting by OCR. The transcription
can contain recognition glitches: misread or doubled symbols, broken LaTeX, merged or split words, stray characters.

Rewrite each step as clean, readable math, fixing a glitch only where the student's intended writing is clear from
the step itself and its neighbours. The student's mathematics must stay exactly as they wrote it: keep every number,
operation, result and conclusion, including wrong ones. A student's mistake is not a transcription glitch.

If a step needs no cleanup, copy it unchanged. Return JSON only, one entry per step, same ids, same order:
{"steps": [{"id": "S1", "text": "..."}, {"id": "S2", "text": "..."}]}"""
REWRITERS = {"careful": REWRITE_SYSTEM, "tidy": TIDY_SYSTEM}


def rewrite_prompt(problem: str, steps) -> str:
    lines = "\n".join(f"{s.id}: {s.source_quote.strip()}" for s in steps)
    return f"PROBLEM\n{problem.strip()}\n\nSTUDENT'S STEPS\n{lines}"


def parse_rewrite(text: str, steps) -> dict | None:
    """A candidate extraction (quotes unchanged, texts from the reply), or None if the reply is unusable."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    text = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text, flags=re.I)
    try:
        obj = json.loads(text)
    except ValueError:
        m = re.search(r"\{.*\}", text, flags=re.S)
        try:
            obj = json.loads(m.group()) if m else None
        except ValueError:
            obj = None
    items = obj.get("steps") if isinstance(obj, dict) else None
    if not isinstance(items, list):
        return None
    by_id = {str(i.get("id", "")).strip().upper(): i.get("text") for i in items if isinstance(i, dict)}
    out = []
    for s in steps:
        t = by_id.get(s.id.upper())
        out.append({"id": s.id, "source_quote": s.source_quote,
                    "text": t.strip() if isinstance(t, str) and t.strip() else s.source_quote})
    return {"steps": out}


def explicit_rewrite(model: str, problem: str, steps, usage: dict | None = None, style: str = "careful") -> dict:
    """Returns {"steps": [{"id", "source_quote", "text"}]}; on an unusable reply, the quotes themselves.
    style: "careful" (spell out stated calculations, resolve references) or "tidy" (clean up OCR glitches)."""
    from math_verifier.llm import complete
    text, meta = complete(model, REWRITERS[style], rewrite_prompt(problem, steps),
                          max_tokens=120 * len(steps) + 400, temperature=0.0)
    if usage is not None:
        usage["cost_usd"] = usage.get("cost_usd", 0.0) + ((meta or {}).get("cost_usd") or 0.0)
    cand = parse_rewrite(text, steps)
    if cand is None:
        if usage is not None:
            usage["rewrite_unusable"] = True
        return {"steps": [{"id": s.id, "source_quote": s.source_quote, "text": s.source_quote} for s in steps]}
    return cand
