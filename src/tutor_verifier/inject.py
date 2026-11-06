"""Synthetic error injection (rubric section 3). Works on a burst's text plus its claims.

Every injector changes exactly one thing and returns an InjectionRecord, or None when the type
does not apply to that claim. Programmatic only; the LLM-rewrite path for text with no explicit
numbers is a separate, hand-checked step.
"""
from __future__ import annotations
import random, re
from dataclasses import dataclass, asdict
from fractions import Fraction
from typing import Callable, Optional
from .schema import Claim
from .numwords import find_number, int_to_words, words_to_int, ORDINALS

ERROR_TYPES = ["arith_result", "sign", "wrong_op", "off_by_one", "fraction_simplify",
               "bad_step_good_end", "good_steps_bad_end"]


@dataclass
class InjectionRecord:
    case_id: str
    claim_id: str
    error_type: str
    original_text: str
    modified_text: str
    original_span: str
    modified_span: str
    correct_value: str
    injected_value: str

    def to_dict(self) -> dict:
        return asdict(self)


def _replace(text: str, span: str, start: int, end: int, new: str) -> tuple[str, str]:
    """Replace text[start:end] (which lies inside `span`) and return (new_text, new_span)."""
    new_text = text[:start] + new + text[end:]
    s0 = text.index(span)
    new_span = new_text[s0: s0 + len(span) - (end - start) + len(new)]
    return new_text, new_span


def _rhs_int(claim: Claim) -> Optional[int]:
    r = claim.formal.rhs.strip() if claim.formal else None
    return int(r) if r and re.fullmatch(r"-?\d+", r) else None


def _rhs_fraction(claim: Claim) -> Optional[Fraction]:
    r = claim.formal.rhs.strip() if claim.formal else None
    return Fraction(r) if r and re.fullmatch(r"\d+/\d+", r) else None


def _rhs_decimal(claim: Claim) -> Optional[str]:
    r = claim.formal.rhs.strip() if claim.formal else None
    return r if r and re.fullmatch(r"\d+\.\d+", r) else None


def _plausible_wrong(n: int, rng: random.Random) -> int:
    cands = {n + 1, n - 1, n + 10, n - 10}
    if n >= 100:
        cands |= {n + 100, n - 100}
    s = str(abs(n))
    for i in range(len(s) - 1):
        if s[i] != s[i + 1]:
            cands.add(int(s[:i] + s[i + 1] + s[i] + s[i + 2:]) * (1 if n >= 0 else -1))
    cands = sorted(c for c in cands if c != n and c >= 0)
    return rng.choice(cands)


def _find_last_number(span: str, value: int):
    """Location of the LAST occurrence of `value` in span (results come last: 'Divide by 4 -> x = 4')."""
    digit_hits = list(re.finditer(rf"(?<![\d.]){value}(?![\d.])", span))
    if digit_hits:
        m = digit_hits[-1]
        return (m.start(), m.end())
    return find_number(span, value)


def _swap_number(text: str, claim: Claim, value: int, new: int) -> Optional[tuple[str, str]]:
    span = claim.span
    loc = _find_last_number(span, value)
    if loc is None:
        return None
    s0 = text.index(span)
    start, end = s0 + loc[0], s0 + loc[1]
    as_words = not span[loc[0]:loc[1]].isdigit()
    rep = int_to_words(new) if as_words else str(new)
    return _replace(text, span, start, end, rep)


def inject_arith_result(text, claim, rng, case_id="") -> Optional[InjectionRecord]:
    if claim.formal is None or claim.formal.rel != "=":
        return None  # changing one side of "-1/4 < 0" to "-1/4 < 10" leaves a true statement
    n = _rhs_int(claim)
    if n is not None:
        new = _plausible_wrong(n, rng)
        out = _swap_number(text, claim, n, new)
        if out:
            return InjectionRecord(case_id, claim.id, "arith_result", text, out[0], claim.span, out[1], str(n), str(new))
    d = _rhs_decimal(claim)
    if d is not None and d in claim.span:
        whole, frac = d.split(".")
        digits = list(frac)
        i = rng.randrange(len(digits))
        digits[i] = str((int(digits[i]) + rng.choice([1, -1])) % 10)
        new = f"{whole}.{''.join(digits)}"
        s0 = text.index(claim.span) + claim.span.index(d)
        nt, ns = _replace(text, claim.span, s0, s0 + len(d), new)
        return InjectionRecord(case_id, claim.id, "arith_result", text, nt, claim.span, ns, d, new)
    return None


def inject_fraction_simplify(text, claim, rng, case_id="") -> Optional[InjectionRecord]:
    f = _rhs_fraction(claim)
    if f is None or claim.formal.rhs not in claim.span:
        return None
    a, b = map(int, claim.formal.rhs.split("/"))
    cands = [(a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)]
    cands = [(x, y) for x, y in cands if x > 0 and y > 1 and Fraction(x, y) != f]
    x, y = rng.choice(cands)
    new = f"{x}/{y}"
    s0 = text.index(claim.span) + claim.span.index(claim.formal.rhs)
    nt, ns = _replace(text, claim.span, s0, s0 + len(claim.formal.rhs), new)
    return InjectionRecord(case_id, claim.id, "fraction_simplify", text, nt, claim.span, ns, claim.formal.rhs, new)


_OPS = [  # (pattern, replacement, operator the claim's formal must contain for the word to be arithmetic)
    (r"\btimes\b", "plus", "*"), (r"\bmultiplied by\b", "added to", "*"), (r"\s[x×]\s", " + ", "*"), (r"\s\*\s", " + ", "*"),
    (r"\bplus\b", "times", "+"), (r"\s\+\s", " - ", "+"),
    (r"\bminus\b", "plus", "-"), (r"\btake away\b", "plus", "-"), (r"\s-\s", " + ", "-"),
    (r"\bdivided by\b", "minus", "/"), (r"\s÷\s", " - ", "/"), (r"\s/\s", " - ", "/"),
]


def inject_wrong_op(text, claim, rng, case_id="") -> Optional[InjectionRecord]:
    span = claim.span
    formal = f"{claim.formal.lhs} {claim.formal.rhs}" if claim.formal else ""
    # "we moved the decimal 5 times" is not a multiplication; only swap words whose operator the formal uses.
    hits = [(m, rep) for pat, rep, op in _OPS if op in formal for m in re.finditer(pat, span, re.IGNORECASE)]
    if not hits:
        return None
    m, rep = rng.choice(hits)
    if m.group().startswith(" "):
        rep = rep  # symbol forms already include spaces
    s0 = text.index(span)
    nt, ns = _replace(text, span, s0 + m.start(), s0 + m.end(), rep)
    return InjectionRecord(case_id, claim.id, "wrong_op", text, nt, span, ns, m.group().strip(), rep.strip())


def inject_off_by_one(text, claim, rng, case_id="") -> Optional[InjectionRecord]:
    span = claim.span
    for i, w in enumerate(ORDINALS[1:-1], start=1):
        m = re.search(rf"\b{w}\b", span, re.IGNORECASE)
        if m:
            new = ORDINALS[i + 1]
            s0 = text.index(span)
            nt, ns = _replace(text, span, s0 + m.start(), s0 + m.end(), new)
            return InjectionRecord(case_id, claim.id, "off_by_one", text, nt, span, ns, w, new)
    n = _rhs_int(claim)
    if n is not None and 0 <= n <= 20:
        new = n + rng.choice([1, -1]) if n > 0 else 1
        out = _swap_number(text, claim, n, new)
        if out:
            return InjectionRecord(case_id, claim.id, "off_by_one", text, out[0], span, out[1], str(n), str(new))
    return None


def inject_sign(text, claim, rng, case_id="") -> Optional[InjectionRecord]:
    span = claim.span
    m = re.search(r"\bnegative\s+", span, re.IGNORECASE) or re.search(r"(?<![\w.])-(?=\d)", span)
    if not m:
        return None
    s0 = text.index(span)
    nt, ns = _replace(text, span, s0 + m.start(), s0 + m.end(), "")
    return InjectionRecord(case_id, claim.id, "sign", text, nt, span, ns, m.group().strip() or "-", "")


def inject_good_steps_bad_end(text, claim, rng, case_id="", claims=()) -> Optional[InjectionRecord]:
    if claim.kind != "conclusion":
        return None
    r = inject_arith_result(text, claim, rng, case_id) or inject_fraction_simplify(text, claim, rng, case_id)
    if r:
        r.error_type = "good_steps_bad_end"
    return r


def inject_bad_step_good_end(text, claim, rng, case_id="", claims=()) -> Optional[InjectionRecord]:
    if claim.kind != "step" or not any(claim.id in c.depends_on for c in claims):
        return None
    r = inject_arith_result(text, claim, rng, case_id) or inject_fraction_simplify(text, claim, rng, case_id)
    if r:
        r.error_type = "bad_step_good_end"
    return r


INJECTORS: dict[str, Callable] = {
    "arith_result": inject_arith_result, "sign": inject_sign, "wrong_op": inject_wrong_op,
    "off_by_one": inject_off_by_one, "fraction_simplify": inject_fraction_simplify,
    "bad_step_good_end": inject_bad_step_good_end, "good_steps_bad_end": inject_good_steps_bad_end,
}


def inject(text: str, claims: list[Claim], error_type: str, rng: random.Random, case_id: str = "") -> Optional[InjectionRecord]:
    """Try `error_type` on each checkable claim in random order; first success wins."""
    fn = INJECTORS[error_type]
    order = [c for c in claims if c.formal is not None and c.span in text]
    rng.shuffle(order)
    for c in order:
        r = fn(text, c, rng, case_id, claims=claims) if error_type.endswith("_end") else fn(text, c, rng, case_id)
        if r and r.modified_text != text:
            return r
    return None
