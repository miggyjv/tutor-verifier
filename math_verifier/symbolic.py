"""Final-answer equivalence for competition problems (hard mode), where answers are LaTeX expressions: fractions,
radicals, intervals, tuples. Uses math-verify (SymPy) when it is installed; without it, nothing ever matches, which
only costs the v3/v4 rules their shortcut (more readings), never a wrong confirmation.

Switched on with TV_ANSWER_MATCH=symbolic (experiments set it for the hard splits)."""
from __future__ import annotations
import logging
import os


def enabled() -> bool:
    return os.environ.get("TV_ANSWER_MATCH", "numeric") == "symbolic"


def answer_matches(steps: list[str], answer_key: str) -> bool:
    """True when the student's last step states an answer equivalent to the key's final (boxed) answer."""
    try:
        from math_verify import parse, verify
    except ImportError:
        return False
    logging.getLogger("math_verify").setLevel(logging.ERROR)
    tail = next((s for s in reversed(steps) if any(ch.isdigit() for ch in s) or "\\" in s), "")
    if not tail or not answer_key:
        return False
    try:
        gold = parse(answer_key, parsing_timeout=None)        # signal-based timeouts fail off the main thread
        pred = parse(tail, parsing_timeout=None)
        return bool(gold and pred and verify(gold, pred, timeout_seconds=None))
    except Exception:                                         # an unparseable expression is not a match
        return False
