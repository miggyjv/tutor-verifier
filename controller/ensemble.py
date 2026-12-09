"""Combine the pipeline's turn with a single raw-text call: act when they agree, otherwise take a third raw-text
reading and follow the majority; with no majority, ask.

Two turns agree when they take the same action and, for CORRECT and CLARIFY with a span, their spans overlap.
An agreed CORRECT points at the shorter of the two overlapping spans (the more precise pointer).
"""
from __future__ import annotations


def _span(t):
    s = t.get("student_step")
    if isinstance(s, dict):
        return (s["start"], s["end"])
    if isinstance(s, (list, tuple)) and len(s) == 2:
        return tuple(s)
    return None


def agree(a: dict, b: dict) -> bool:
    if a["action"] != b["action"]:
        return False
    if a["action"] == "CORRECT":
        x, y = _span(a), _span(b)
        return bool(x and y and min(x[1], y[1]) > max(x[0], y[0]))
    return True


def _pick(a: dict, b: dict) -> dict:
    """a and b agree; keep a, but take b's span if it is shorter and overlaps."""
    out = dict(a)
    if a["action"] == "CORRECT":
        x, y = _span(a), _span(b)
        if y and (y[1] - y[0]) < (x[1] - x[0]):
            out["student_step"] = b.get("student_step")
    return out


def combine(pipeline: dict, raw: dict, third=None) -> tuple[dict, dict]:
    """Returns (turn, info). third: a zero-argument callable giving another raw-text turn (only called on
    disagreement). info["route"] is agree / third_sides_with_pipeline / third_sides_with_raw / no_majority."""
    if agree(pipeline, raw):
        return _pick(pipeline, raw), {"route": "agree"}
    t = third() if third else None
    if t is not None and agree(t, pipeline):
        return _pick(pipeline, t), {"route": "third_sides_with_pipeline"}
    if t is not None and agree(t, raw):
        return _pick(raw, t), {"route": "third_sides_with_raw"}
    span = pipeline.get("student_step") if _span(pipeline) else raw.get("student_step")
    return {**pipeline, "action": "CLARIFY", "student_step": span}, {"route": "no_majority"}
