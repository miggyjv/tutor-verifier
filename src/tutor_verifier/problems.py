"""Problem bank: text-only problems sampled from public question banks (docs/dataset.md).

Sources (both MIT-licensed on Hugging Face):
- EleutherAI/hendrycks_math  (MATH, Hendrycks et al. 2021): prealgebra + algebra, levels 3-5.
  Has a worked LaTeX solution with the answer in \\boxed{}.
- toloka/u-math (Chernyshev et al. 2024): differential + integral calculus, text-only items.
  Has a golden answer but no worked solution.

Nothing here involves transcripts or minors; data/problems/ is committed.
"""
from __future__ import annotations
import json, re
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Optional

PROBLEMS_PATH = Path(__file__).resolve().parents[2] / "data" / "problems" / "problems.jsonl"


@dataclass
class Problem:
    id: str                      # "math-algebra-0412", "umath-00143e2e"
    source: str                  # "MATH" | "U-MATH"
    source_id: str               # row index or uuid in the source bank
    subject: str                 # prealgebra | algebra | differential_calc | integral_calc
    level: Optional[str]         # MATH level ("3".."5") or None
    problem: str                 # LaTeX problem statement
    answer: str                  # reference final answer (boxed content for MATH, golden_answer for U-MATH)
    reference_solution: Optional[str] = None  # MATH worked solution; None for U-MATH
    license: str = "MIT"
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def extract_boxed(solution: str) -> list[str]:
    """Contents of every \\boxed{...} in a LaTeX string, with nested braces handled."""
    out = []
    for m in re.finditer(r"\\boxed\s*\{", solution):
        depth, i = 1, m.end()
        while i < len(solution) and depth:
            depth += {"{": 1, "}": -1}.get(solution[i], 0)
            i += 1
        if depth == 0:
            out.append(solution[m.end(): i - 1].strip())
    return out


_STRIP = [
    (r"\\left|\\right", ""), (r"\\!|\\,|\\;|\\:|\\quad|\\qquad|~", ""), (r"\\text\{\s*[a-zA-Z ]*\}", ""),
    (r"\\dfrac|\\tfrac", r"\\frac"), (r"\^\{\\circ\}|\^\\circ|°", ""), (r"\\\$|\$", ""), (r"\s+", ""),
    (r"\\%|%", ""), (r"\\cdot", "*"), (r"\\times", "*"), (r"\\mathrm\{([^}]*)\}", r"\1"),
]


def normalize_answer(a: str) -> str:
    a = re.sub(r"^\s*(the\s+)?final\s+answer\s*(is|:)?\s*", "", a.strip(), flags=re.I)
    # MATH writes "\frac 59" and "\frac{5}9": give every \frac braces around both arguments.
    a = re.sub(r"\\frac\s*(\d)\s*(\d)", r"\\frac{\1}{\2}", a)
    a = re.sub(r"\\frac\s*\{([^{}]*)\}\s*(\d)", r"\\frac{\1}{\2}", a)
    a = re.sub(r"\\frac\s*(\d)\s*\{([^{}]*)\}", r"\\frac{\1}{\2}", a)
    for pat, rep in _STRIP:
        a = re.sub(pat, rep, a)
    a = a.rstrip(".")
    return a


def _as_number(a: str) -> Optional[float]:
    a = normalize_answer(a).replace(",", "")
    m = re.fullmatch(r"-?\\frac\{(-?\d+)\}\{(\d+)\}", a)
    if m:
        return int(m.group(1)) / int(m.group(2)) * (-1 if a.startswith("-") else 1)
    m = re.fullmatch(r"(-?\d+)/(\d+)", a)
    if m:
        return int(m.group(1)) / int(m.group(2))
    try:
        return float(a)
    except ValueError:
        pass
    # "127books" or "x=127": exactly one number in the string, and nothing else numeric.
    nums = re.findall(r"-?\d+(?:\.\d+)?(?:/\d+)?|-?\\frac\{-?\d+\}\{\d+\}", a)
    if len(nums) == 1 and not re.search(r"[a-zA-Z]\^|\\sqrt|\\pi|\\int", a):
        return _as_number(nums[0]) if nums[0] != a else None
    return None


def answers_match(got: str, want: str) -> Optional[bool]:
    """True/False when the two answers can be compared cheaply (same normalized string, or same
    number); None when they cannot (needs a human or a judge model)."""
    if normalize_answer(got) == normalize_answer(want):
        return True
    g, w = _as_number(got), _as_number(want)
    if g is not None and w is not None:
        return abs(g - w) <= 1e-9 * max(1.0, abs(w))
    return None  # one side is a number and the other is not parseable: let a judge decide


def load_problems(path: Path = PROBLEMS_PATH) -> list[Problem]:
    with path.open() as f:
        return [Problem(**json.loads(line)) for line in f if line.strip()]


def save_problems(problems: list[Problem], path: Path = PROBLEMS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for p in problems:
            f.write(json.dumps(p.to_dict(), ensure_ascii=False) + "\n")
