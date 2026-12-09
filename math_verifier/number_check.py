"""The model-free number check: the first step whose result appears nowhere in the answer key or the problem."""
from __future__ import annotations
import re
from fractions import Fraction

NUM = r"\d[\d,]*(?:\.\d+)?"
EQ = re.compile(r"((?:\(?\s*\$?%s%%?\s*\)?\s*[-+*/x×÷]\s*)+\(?\s*\$?%s%%?\s*\)?)\s*=\s*\$?(%s)" % (NUM, NUM, NUM))


def _frac(s: str) -> Fraction:
    return Fraction(s.replace(",", "").rstrip("."))


def numbers(text: str) -> set[Fraction]:
    return {_frac(x) for x in re.findall(NUM, text)}


def result_numbers(step: str) -> set[Fraction]:
    """What the step concludes: the right-hand sides of its equations, else its last number."""
    rhs = {_frac(m.group(2)) for m in EQ.finditer(step)}
    if rhs:
        return rhs
    found = re.findall(NUM, step)
    return {_frac(found[-1])} if found else set()


def reference_flags(item: dict) -> list[bool]:
    """Per step: True when the step's result appears in neither the reference solution nor the problem."""
    known = numbers(item["reference"]) | numbers(item["problem"])
    return [bool(res) and not (res <= known) for res in map(result_numbers, item["steps"])]


def evidence_lines(item: dict) -> list[str]:
    """The same check, worded for a prompt. Evidence only: it wrongly flags about 1 in 5 correct steps."""
    known = numbers(item["reference"]) | numbers(item["problem"])
    out = []
    for n, step in enumerate(item["steps"], 1):
        odd = sorted(result_numbers(step) - known)
        if odd:
            shown = ", ".join(str(float(x)).rstrip("0").rstrip(".") for x in odd)
            out.append(f"Step {n} arrives at {shown}, which appears nowhere in the answer key or the problem.")
    return out
