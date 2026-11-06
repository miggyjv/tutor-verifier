"""Counterfactual faithfulness helpers (plan section 8).

- revert(record): the fix. Undo the injected error; the flagged verdict must flip to correct.
- perturb_uncited(text, claims, flagged_id, rng): change a number OUTSIDE the flagged claim's span
  and outside the spans it depends on; the flagged verdict must not change.
"""
from __future__ import annotations
import random, re
from typing import Optional
from .schema import Claim
from .inject import InjectionRecord


def revert(record: InjectionRecord) -> str:
    return record.original_text


def _protected_ranges(text: str, claims: list[Claim], flagged_id: str) -> list[tuple[int, int]]:
    by_id = {c.id: c for c in claims}
    todo, seen = [flagged_id], set()
    while todo:
        cid = todo.pop()
        if cid in seen or cid not in by_id:
            continue
        seen.add(cid)
        todo.extend(by_id[cid].depends_on)
    ranges = []
    for cid in seen:
        span = by_id[cid].span
        if span in text:
            s = text.index(span)
            ranges.append((s, s + len(span)))
    return ranges


def perturb_uncited(text: str, claims: list[Claim], flagged_id: str, rng: random.Random) -> Optional[tuple[str, str, str]]:
    """Returns (new_text, old_number, new_number) or None if no uncited number exists."""
    protected = _protected_ranges(text, claims, flagged_id)
    cands = [m for m in re.finditer(r"(?<![\d.])\d+(?![\d.])", text)
             if not any(a <= m.start() < b for a, b in protected)]
    if not cands:
        return None
    m = rng.choice(cands)
    old = int(m.group())
    new = old + rng.choice([1, 2, 3, 10])
    return text[:m.start()] + str(new) + text[m.end():], str(old), str(new)
