"""Number words <-> integers, enough for grade 2 to 7 transcripts (0 to 999,999)."""
from __future__ import annotations
import re

_UNITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
          "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_W2N = {w: i for i, w in enumerate(_UNITS)} | {w: 10 * i for i, w in enumerate(_TENS) if w}
_SCALE = {"hundred": 100, "thousand": 1000}
ORDINALS = ["zeroth", "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth",
            "eleventh", "twelfth"]

_WORD = r"(?:" + "|".join(sorted(_W2N, key=len, reverse=True)) + r"|hundred|thousand|and)"
NUMBER_PHRASE_RE = re.compile(rf"\b{_WORD}(?:[\s-]+{_WORD})*\b", re.IGNORECASE)


def words_to_int(phrase: str) -> int | None:
    toks = [t for t in re.split(r"[\s-]+", phrase.lower().strip()) if t and t != "and"]
    if not toks:
        return None
    total = cur = 0
    for t in toks:
        if t in _W2N:
            cur += _W2N[t]
        elif t == "hundred":
            cur = (cur or 1) * 100
        elif t == "thousand":
            total += (cur or 1) * 1000
            cur = 0
        else:
            return None
    return total + cur


def int_to_words(n: int) -> str:
    if n < 0:
        return "negative " + int_to_words(-n)
    if n < 20:
        return _UNITS[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else "-" + _UNITS[n % 10])
    if n < 1000:
        rest = n % 100
        return _UNITS[n // 100] + " hundred" + ("" if rest == 0 else " " + int_to_words(rest))
    rest = n % 1000
    return int_to_words(n // 1000) + " thousand" + ("" if rest == 0 else " " + int_to_words(rest))


def find_number(text: str, value: int) -> tuple[int, int] | None:
    """Locate `value` in `text` as digits or as words. Returns (start, end) or None."""
    for m in re.finditer(r"(?<![\d.])\d+(?![\d.])", text):
        if int(m.group()) == value:
            return m.span()
    for m in NUMBER_PHRASE_RE.finditer(text):
        if words_to_int(m.group()) == value and m.group().lower() not in ("and",):
            return m.span()
    return None
