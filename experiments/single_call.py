"""Single-call baseline: one model reads the problem, the answer key and the student's raw text, and picks the
action itself. No extractor, no fidelity gate, no math verifier; controller/head.py anchors its quote to the
student's words. Used for the Opus-class comparison (and the same prompt with the 27B, for scale)."""
from __future__ import annotations
import json, re, time

from controller.head import act
from math_verifier.llm import complete

SYSTEM = """You are a math tutor reading a student's written solution to a word problem. You are given the problem,
an answer key (one correct solution) and the student's solution as they wrote it.

Decide what to tell the student:
- CONFIRM when no step of the student's work is wrong;
- CORRECT when you can point at the FIRST wrong step;
- CLARIFY when you cannot tell whether a step is wrong.

What counts as wrong: a step uses the wrong quantity or the wrong operation for this problem, misreads what the
problem says, computes something incorrectly, or states an answer that is not what was asked.

What does not count as wrong:
- a correct method that differs from the answer key, a different order of steps, or two key steps merged into
  one. The answer key shows one correct way, not the only way;
- wording, units left off, or rounding that does not change the result;
- a later step that is wrong only because it carries forward an earlier wrong number. Point at the earlier one.

Return one JSON object and nothing else:
{"action": "CONFIRM" | "CORRECT" | "CLARIFY",
 "quote": the student's own words for the first wrong step (or the step you are unsure about), copied exactly
          character for character from the solution, or null for CONFIRM,
 "reason": under 25 words}"""


def prompt(problem: str, answer_key: str, student: str) -> str:
    return f"PROBLEM\n{problem.strip()}\n\nANSWER KEY\n{answer_key.strip()}\n\nSTUDENT'S SOLUTION\n{student.strip()}"


def parse(text: str) -> dict | None:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    for m in reversed(list(re.finditer(r"\{.*\}", text, flags=re.S))):
        try:
            obj = json.loads(m.group())
            if isinstance(obj, dict) and "action" in obj:
                return obj
        except ValueError:
            continue
    return None


def single_call_turn(problem: str, answer_key: str, student: str, model: str, temperature: float = 0.0) -> dict:
    """One turn: returns the controller-head result plus cost and latency."""
    t0 = time.monotonic()
    try:
        text, meta = complete(model, SYSTEM, prompt(problem, answer_key, student), max_tokens=600,
                              temperature=temperature)
    except RuntimeError as exc:
        text, meta = "", {"cost_usd": 0.0, "error": str(exc)[:200]}
    decision = parse(text) or {}
    out = act(student, decision, usage={"single_call_cost_usd": meta.get("cost_usd") or 0.0})
    out["trace"].append(dict(stage="single_call_reply", parsed=bool(decision), error=meta.get("error")))
    out["cost_usd"] = meta.get("cost_usd") or 0.0
    out["latency_s"] = round(time.monotonic() - t0, 2)
    out["model"] = model
    out["reasoning"] = meta.get("reasoning")
    return out
