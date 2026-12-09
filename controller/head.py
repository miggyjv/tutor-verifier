"""Controller head for systems that do not produce steps: a single model call that reads the raw student text and
names an action and a quote. The head anchors the quote in the student's words, so its feedback points at an
exact character span like the pipeline's, and turns anything it cannot anchor into a clarifying question."""
from __future__ import annotations
import difflib
import re
from dataclasses import asdict

from extractor.extraction import Step, compact, sentence_split

ACTIONS = ("CONFIRM", "CORRECT", "CLARIFY")


def anchor(student: str, quote: str | None) -> Step | None:
    """The student span a quote refers to: an exact match first (ignoring whitespace), else the sentence that
    contains most of it, else None. Returns a Step with character offsets into the student's text."""
    if not isinstance(quote, str) or not quote.strip():
        return None
    q = compact(quote).strip(" \"'“”")
    flat, index = [], []
    for i, ch in enumerate(student):                      # whitespace-insensitive exact search
        if ch.isspace():
            if flat and flat[-1] == " ":
                continue
            flat.append(" ")
        else:
            flat.append(ch)
        index.append(i)
    flat_s = "".join(flat)
    at = flat_s.find(q)
    if at >= 0 and q:
        a, b = index[at], index[at + len(q) - 1] + 1
        return Step("S1", student[a:b], student[a:b], a, b)
    best, best_score = None, 0.0
    for s in sentence_split(student):
        m = difflib.SequenceMatcher(None, compact(s.source_quote).lower(), q.lower(), autojunk=False)
        score = sum(blk.size for blk in m.get_matching_blocks()) / max(len(q), 1)
        if score > best_score:
            best, best_score = s, score
    return best if best is not None and best_score >= 0.6 else None


def act(student: str, decision: dict, usage: dict | None = None) -> dict:
    """Turn {"action", "quote", "feedback"} from a single call into a turn result shaped like run_tutor's."""
    action = str((decision or {}).get("action", "")).upper().strip()
    trace = [dict(stage="single_call", action=action or None)]
    step = anchor(student, (decision or {}).get("quote"))
    if action not in ACTIONS:
        trace.append(dict(stage="head", reason="unreadable_action"))
        action = "CLARIFY"
    if action == "CORRECT" and step is None:
        trace.append(dict(stage="head", reason="quote_not_found", route="clarify"))
        action = "CLARIFY"
    if action == "CONFIRM":
        step, feedback = None, "I didn't find a math error in the steps you provided."
    elif action == "CORRECT":
        feedback = (f"Please recheck “{step.source_quote.strip()}”. "
                    "Can you verify the calculation or explain how that result follows?")
    elif step is not None:
        feedback = f"Can you explain how you got “{step.source_quote.strip()}”?"
    else:
        feedback = "Can you show the calculation or reasoning between your steps?"
    return dict(action=action, feedback=feedback, policy="single-call", trace=trace,
                steps=[asdict(step)] if step else [], student_step=asdict(step) if step else None,
                math=None, usage=usage or {})


def feedback_for(student: str, action: str, span) -> str:
    """Feedback text for an action and a student span (dict with start/end, or [start, end], or None)."""
    if isinstance(span, dict):
        span = (span["start"], span["end"])
    quote = student[span[0]:span[1]].strip() if span else None
    if action == "CONFIRM":
        return "I didn't find a math error in the steps you provided."
    if action == "CORRECT" and quote:
        return f"Please recheck “{quote}”. Can you verify the calculation or explain how that result follows?"
    if quote:
        return f"Can you explain how you got “{quote}”?"
    return "Can you show the calculation or reasoning between your steps?"
