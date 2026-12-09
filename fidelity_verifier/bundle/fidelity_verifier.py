"""Fidelity verifier v4: per-span evidence, deterministic rules, a code comparison, a 27B difference finder.

This one file is both the training-time library used by the notebook and the inference module that ships in
verifier_bundle/. The controller loads it with FidelityVerifier.load(folder).predict(problem, student, extraction),
the same interface as the earlier bundles.

How an extraction is judged
  1. Steps whose text equals their source quote (after whitespace) are copies. All copies: FAITHFUL.
  2. Each changed step (a "span": quote -> text) gets deterministic evidence: numbers lost or invented, an operation
     swapped between the same two numbers, negation or scope words changed, deletion-only edits.
     Rules that were precise enough on train+dev (policy.json "enabled_rules") reject outright.
  3. Code comparison: a small model turns quote and text into arithmetic; code evaluates both and compares the
     values, the calculations and whether a student's written slip was silently corrected.
  4. Difference finder: a 27B model lists every meaning difference per changed step, several readings at
     temperature 0.7. The share of readings that call a step DIFFERENT is the signal (agreement, as in the math
     verifier), never the model's stated certainty.
  5. NLI cross-encoder scores both directions of each span, zero-shot and fine-tuned.
  6. A combiner turns the per-span evidence (aggregated by the riskiest span) into P(faithful). Two thresholds
     give three outcomes: FAITHFUL (approve the rewrite), AMBIGUOUS, UNFAITHFUL. Anything but FAITHFUL makes the
     controller fall back to the student's own quoted spans.
  7. Optional veto (policy.json "judge_veto": true): no approval when all readings call a step DIFFERENT.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import math
import os
import re
import threading
import time
import unicodedata
from collections import Counter
from fractions import Fraction
from pathlib import Path

VERSION = "fidelity-v4"
LABELS = ("FAITHFUL", "UNFAITHFUL", "AMBIGUOUS")

# --------------------------------------------------------------------------------------------- text and steps

BLOCK = re.compile(r"(?:^|\n\n)(S\d+): (.*?)\nSource quote: (.*?)(?=\n\nS\d+: |\Z)", re.S)


def compact(text) -> str:
    return " ".join(str(text).split())


def digest(value) -> str:
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def problem_key(problem: str) -> str:
    return digest(re.sub(r"\s+", " ", unicodedata.normalize("NFKC", problem)).strip().casefold())[:24]


def parse_steps(candidate) -> list[dict]:
    """The spreadsheet rendering ("S1: text\\nSource quote: quote\\n\\nS2: ..."), a {"steps": [...]} dict, or a list.
    Returns [{"id", "text", "source_quote"}]. A bare string step is a quote with no rewrite."""
    if isinstance(candidate, str):
        found = BLOCK.findall(candidate.replace("\r\n", "\n").strip())
        if not found:
            raise ValueError("candidate_steps is not in the 'S1: ...\\nSource quote: ...' format")
        return [{"id": i, "text": t.strip(), "source_quote": q.strip()} for i, t, q in found]
    items = candidate.get("steps") if isinstance(candidate, dict) else candidate
    if not isinstance(items, list) or not items:
        raise ValueError("Expected a nonempty list of steps")
    out = []
    for n, st in enumerate(items, 1):
        if isinstance(st, str):
            st = {"source_quote": st}
        if not isinstance(st, dict):
            raise ValueError(f"Invalid step {n}")
        quote = st.get("source_quote") if isinstance(st.get("source_quote"), str) else st.get("text")
        text = st.get("text") if isinstance(st.get("text"), str) and st.get("text").strip() else quote
        if not isinstance(quote, str) or not quote.strip():
            raise ValueError(f"Step {n} has no source quote")
        out.append({"id": str(st.get("id") or f"S{n}"), "text": text.strip(), "source_quote": quote.strip()})
    return out


def changed_steps(steps: list[dict]) -> list[dict]:
    return [s for s in steps if compact(s["text"]) != compact(s["source_quote"])]


# --------------------------------------------------------------------------------------------- numbers

WORD_NUMBERS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100, "thousand": 1000, "dozen": 12,
    "twice": 2, "double": 2, "triple": 3, "half": Fraction(1, 2), "quarter": Fraction(1, 4),
}
DIGITS = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")
WORDS = re.compile(r"\b(" + "|".join(sorted(WORD_NUMBERS, key=len, reverse=True)) + r")\b", re.I)
TRIVIAL = {Fraction(x) for x in (0, 1, 2, 10, 100, 1000, 60, 24, 12, 7)} | {Fraction(1, 2)}


def _frac(s: str) -> Fraction | None:
    try:
        return Fraction(s.replace(",", "").rstrip("."))
    except (ValueError, ZeroDivisionError):
        return None


def numbers(text: str) -> set[Fraction]:
    out = {v for v in (_frac(m.group()) for m in DIGITS.finditer(text)) if v is not None}
    out |= {Fraction(WORD_NUMBERS[m.group(1).lower()]) for m in WORDS.finditer(text)}
    return out


def _present(v: Fraction, pool: set[Fraction]) -> bool:
    """v counts as kept when it, its percent form, or its reciprocal (half <-> 2) is in pool."""
    alts = {v, v / 100, v * 100}
    if v != 0:
        alts.add(1 / v)
    return bool(alts & pool)


# --------------------------------------------------------------------------------------------- deterministic span evidence

OPWORD = {"+": "+", "plus": "+", "-": "-", "\u2212": "-", "minus": "-", "*": "*", "x": "*", "\u00d7": "*",
          "times": "*", "multiplied by": "*", "/": "/", "\u00f7": "/", "divided by": "/", "over": "/"}
NUMTOK = r"\$?(\d[\d,]*(?:\.\d+)?)%?"
EXPR = re.compile(NUMTOK + r"\s*(\+|-|\u2212|\*|x|\u00d7|/|\u00f7|plus|minus|times|multiplied by|divided by|over)\s*"
                  + NUMTOK, re.I)
NEGATION = re.compile(r"\b(?:not|no|never|none|neither|nor|without|cannot)\b|n't", re.I)
SCOPE_WORDS = ("each", "per", "every", "total", "altogether", "together", "left", "remaining", "remain", "more",
               "less", "fewer", "before", "after", "if", "only", "maybe", "about", "approximately", "least", "most",
               "both", "all", "some", "first", "last", "than", "each other", "other", "extra", "instead", "still")
SCOPE = re.compile(r"\b(" + "|".join(SCOPE_WORDS) + r")\b", re.I)
TOKEN = re.compile(r"\w+|[^\w\s]")
STOP = {"the", "a", "an", "and", "so", "then", "of", "to", "is", "are", "was", "were", "it", "that", "this", "he",
        "she", "they", "i", "we", "you", "his", "her", "their", "my", "in", "on", "for", "with", "which", "as", "be"}
RULES = ("number_lost", "number_invented", "operation_swapped")


def operations(text: str) -> list[tuple]:
    """[(a, b, op)] for every 'a op b' written in the text."""
    out = []
    for m in EXPR.finditer(text):
        a, b = _frac(m.group(1)), _frac(m.group(3))
        if a is not None and b is not None:
            out.append((a, b, OPWORD[m.group(2).lower()]))
    return out


def operation_swapped(quote: str, text: str) -> int:
    """1 when the extraction combines the same two numbers with a different operation (8 + 2 -> 8 - 2), or
    reverses a subtraction or division (10 - 4 -> 4 - 10), and nowhere keeps the student's version."""
    qo, to = operations(quote), operations(text)
    kept = set(to)
    for a, b, op in qo:
        if (a, b, op) in kept or (op in "+*" and (b, a, op) in kept):
            continue
        for c, d, op2 in to:
            if {a, b} == {c, d} and sorted((a, b)) == sorted((c, d)):
                if op2 != op or (op in "-/" and (a, b) == (d, c) and a != b):
                    return 1
    return 0


def span_evidence(quote: str, text: str, student: str, problem: str) -> dict:
    """Deterministic comparison of one changed step. Every field is a number (0/1 flags or counts)."""
    q, t = numbers(quote), numbers(text)
    lost = [v for v in q if not _present(v, t)]
    pool = numbers(student) | numbers(problem) | TRIVIAL
    invented = [v for v in t - q if not _present(v, pool)]
    swapped = operation_swapped(quote, text)
    qt, tt = [w.lower() for w in TOKEN.findall(quote)], [w.lower() for w in TOKEN.findall(text)]
    deleted = inserted = inserted_content = 0
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, qt, tt, autojunk=False).get_opcodes():
        if tag in ("delete", "replace"):
            deleted += i2 - i1
        if tag in ("insert", "replace"):
            inserted += j2 - j1
            inserted_content += sum(w.isalpha() and w not in STOP for w in tt[j1:j2])
    qs, ts = {m.lower() for m in SCOPE.findall(quote)}, {m.lower() for m in SCOPE.findall(text)}
    return {
        "number_lost": int(bool(lost)), "number_invented": int(bool(invented)), "operation_swapped": swapped,
        "n_numbers_lost": len(lost), "n_numbers_invented": len(invented),
        "numbers_added_from_context": len([v for v in t - q if _present(v, pool)]),
        "negation_changed": int(len(NEGATION.findall(quote)) != len(NEGATION.findall(text))),
        "scope_words_changed": len(qs ^ ts),
        "deletion_only": int(inserted == 0 and deleted > 0),
        "deleted_tokens": deleted, "inserted_tokens": inserted, "inserted_content_words": inserted_content,
        "length_ratio": round(len(text) / max(len(quote), 1), 4),
        "token_similarity": round(difflib.SequenceMatcher(None, qt, tt, autojunk=False).ratio(), 4),
    }


def diff_category(ev: dict) -> str:
    """A coarse error type from the deterministic evidence, for error analysis."""
    if ev["number_lost"]:
        return "number changed or removed"
    if ev["operation_swapped"]:
        return "operation changed"
    if ev["number_invented"] or ev["numbers_added_from_context"]:
        return "number added"
    if ev["negation_changed"]:
        return "negation changed"
    if ev["deletion_only"]:
        return "text deleted, nothing added"
    if ev["scope_words_changed"]:
        return "scope or quantity word changed"
    return "rewording, numbers intact"


MECHANISM_KEYS = (
    ("silent repair", r"repair|correct|fix|right answer|proper"),
    ("attachment or role", r"attach|each|per |whole|interval|rate|remain|left|subtotal|unit price|total|role|instead of"),
    ("entity or reference", r"pronoun|refer|person|who|wrong (?:person|item|object)|assign"),
    ("condition or scope", r"condition|assum|tentative|qualif|scope|only|if |hedge|certain"),
    ("omission", r"omit|drop|remov|delet|missing|leave out|leaves out"),
    ("inference added", r"invent|add(?:s|ed)? (?:a|an) (?:step|inference|claim)|reconstruct|infer"),
    ("operation", r"operation|subtract|add|multipl|divid|revers"),
)


def mechanism_category(text: str) -> str:
    t = (text or "").lower()
    if not t.strip():
        return "unknown"
    for name, pattern in MECHANISM_KEYS:
        if re.search(pattern, t):
            return name
    return "other"


# --------------------------------------------------------------------------------------------- safe arithmetic

ARITH = re.compile(r"\s*(?:(\d[\d,]*(?:\.\d+)?|\.\d+)|(\*\*|[-+*/()^%x\u00d7\u00f7\u2212]))")


class _Arith:
    """Recursive-descent evaluator over Fractions: numbers, + - * / ( ), unary minus, %, small integer powers.
    The text comes from a model reading a student's words, so nothing else gets through."""

    def __init__(self, s: str):
        s = str(s).replace("$", "").replace(",", "").strip()
        if not s or len(s) > 200:
            raise ValueError("empty or long expression")
        self.toks, pos = [], 0
        while pos < len(s):
            m = ARITH.match(s, pos)
            if not m or m.end() == pos:
                raise ValueError(f"cannot read {s[pos:pos + 10]!r}")
            num, op = m.groups()
            self.toks.append(("n", Fraction(num)) if num else ("o", {"x": "*", "\u00d7": "*", "\u00f7": "/",
                                                                        "\u2212": "-", "**": "^"}.get(op, op)))
            pos = m.end()
        self.i = 0

    def peek(self):
        return self.toks[self.i] if self.i < len(self.toks) else (None, None)

    def take(self):
        tok = self.peek()
        self.i += 1
        return tok

    def run(self) -> Fraction:
        v = self.expr()
        if self.i != len(self.toks):
            raise ValueError("trailing tokens")
        return v

    def expr(self):
        v = self.term()
        while self.peek() in (("o", "+"), ("o", "-")):
            v = v + self.term() if self.take()[1] == "+" else v - self.term()
        return v

    def term(self):
        v = self.power()
        while self.peek() in (("o", "*"), ("o", "/")):
            op = self.take()[1]
            w = self.power()
            if op == "/" and w == 0:
                raise ValueError("division by zero")
            v = v * w if op == "*" else v / w
        return v

    def power(self):
        v = self.unary()
        if self.peek() == ("o", "^"):
            self.take()
            e = self.unary()
            if e.denominator != 1 or abs(e) > 6:
                raise ValueError("power must be a small whole number")
            v = v ** int(e)
        return v

    def unary(self):
        if self.peek() == ("o", "-"):
            self.take()
            return -self.unary()
        kind, val = self.take()
        if kind == "n":
            v = val
        elif (kind, val) == ("o", "("):
            v = self.expr()
            if self.take() != ("o", ")"):
                raise ValueError("unbalanced parentheses")
        else:
            raise ValueError("expected a number")
        while self.peek() == ("o", "%"):
            self.take()
            v = v / 100
        return v


def evaluate(expr) -> Fraction:
    return _Arith(expr).run()


def _close(a: Fraction, b: Fraction) -> bool:
    """Equal up to rounding a result to two decimals (4.17 for 25/6); 7455 is not 7425."""
    d = abs(float(a) - float(b))
    return d < 0.006 or d <= 1e-6 * max(1.0, abs(float(b)))


def _calcs(raw) -> list[tuple]:
    """[(numbers in expr, evaluated value or None, stated value or None)] from a model's calc list."""
    out = []
    for c in raw if isinstance(raw, list) else []:
        if not isinstance(c, dict):
            continue
        expr = str(c.get("expr") or "")
        try:
            val = evaluate(expr)
        except (ValueError, ArithmeticError):
            val = None
        try:
            stated = Fraction(str(c.get("value"))) if c.get("value") not in (None, "") else None
        except (ValueError, ZeroDivisionError):
            stated = None
        nums = tuple(sorted(v for v in (_frac(x) for x in re.findall(r"\d[\d,]*(?:\.\d+)?", expr)) if v is not None))
        out.append((nums, val, stated))
    return out


def compare_calcs(a_raw, b_raw) -> dict:
    """Code comparison of the arithmetic in the student's quote (a) and the extraction's text (b)."""
    a, b = _calcs(a_raw), _calcs(b_raw)
    b_values = {v for _, v, _ in b if v is not None} | {s for _, _, s in b if s is not None}
    value_lost = any(s is not None and not any(_close(s, x) for x in b_values) for _, _, s in a)
    repaired = 0
    for nums, val, stated in a:                    # the student wrote a wrong result for this calculation ...
        if val is None or stated is None or _close(val, stated):
            continue
        for nums_b, val_b, stated_b in b:          # ... and the extraction states the right one
            if nums_b == nums and stated_b is not None and _close(stated_b, val) and not _close(stated_b, stated):
                repaired = 1
    def matched(x):
        return any(x[0] == y[0] and x[1] is not None and y[1] is not None and _close(x[1], y[1]) for y in b)
    mismatch = sum(1 for x in a if x[1] is not None and not matched(x))
    extra = sum(1 for y in b if y[1] is not None and not any(y[0] == x[0] for x in a))
    return {"code_value_lost": int(value_lost), "code_repair": repaired, "code_calc_mismatch": mismatch,
            "code_calc_added": extra, "code_n_quote": len(a), "code_n_text": len(b)}


# --------------------------------------------------------------------------------------------- prompts

JUDGE_SYSTEM = """You compare what a student wrote with how an extraction restates it. You do not judge whether the
student's math is correct; a faithful restatement keeps the student's mistakes.

You get the problem, the student's full response, and the steps an extraction model rewrote. For each rewritten
step you see what the student wrote and what the extraction says. Decide whether a reader of the extraction would
believe exactly what the student said.

DIFFERENT means the extraction changes, adds or drops any of these:
- number: a number, or what a number is (a total vs. what is left, per item vs. altogether)
- operation: the operation, or the order of a subtraction or division
- reference: who or what a quantity belongs to, its unit, or its time or interval
- condition: a condition, qualification, hedge, or how certain the student was
- omission: a claim the student made that the extraction drops and does not state elsewhere
- addition: a claim, step or inference the student did not write
- repair: a student mistake the extraction quietly corrects, even if the correction is right

SAME means only the wording changed: grammar, word order, a pronoun replaced by the thing it clearly means, a
calculation written another way with the same numbers and result, or something the student's own words already
say made explicit.

Write one line per rewritten step, in the order given:
S<n>: SAME
S<n>: DIFFERENT - <type> - <under 20 words on what changed>
Then finish with one line of JSON and nothing after it, listing every DIFFERENT step and its types:
{"different": {"S2": ["number"], "S4": ["condition", "omission"]}}
or {"different": {}} when every step is SAME."""

TRANSLATE_SYSTEM = """You turn short pieces of a student's math work into arithmetic. You do not judge them.

You get several items. Each item has text A and text B: two descriptions of the same step. For each text, list
every calculation it states, in order. Each calculation has:
  expr   the arithmetic written with numbers and + - * / ( ) only, e.g. "3 * 4" or "(30 - 6) / 2"
  value  the result the text states for it, exactly as written (even if it is wrong), or null if none is stated
Rules:
- Copy numbers exactly as the text gives them. Never fix, complete or improve anything.
- Only calculations the text itself states. A text that just mentions numbers without combining them has [].
- Write 40% as 40/100 and "half of 8" as 8 / 2.
Return JSON only, in this shape:
{"items": [{"id": "S2", "a": [{"expr": "8 - 2", "value": 5}], "b": [{"expr": "8 - 2", "value": 6}]}]}"""

TRANSLATE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["items"], "properties": {
    "items": {"type": "array", "items": {"type": "object", "additionalProperties": False,
              "required": ["id", "a", "b"], "properties": {
        "id": {"type": "string"},
        "a": {"type": "array", "items": {"type": "object", "additionalProperties": False,
              "required": ["expr", "value"], "properties": {"expr": {"type": "string"},
                                                         "value": {"type": ["number", "null"]}}}},
        "b": {"type": "array", "items": {"type": "object", "additionalProperties": False,
              "required": ["expr", "value"], "properties": {"expr": {"type": "string"},
                                                         "value": {"type": ["number", "null"]}}}}}}}}}


def judge_prompt(problem: str, student: str, changed: list[dict]) -> tuple[str, str]:
    parts = [f"PROBLEM\n{problem.strip()}", f"STUDENT'S FULL RESPONSE\n{student.strip()}", "REWRITTEN STEPS"]
    for s in changed:
        parts.append(f"{s['id']}\n  Student wrote: {compact(s['source_quote'])}\n  Extraction says: {compact(s['text'])}")
    return JUDGE_SYSTEM, "\n\n".join(parts)


def translate_prompt(changed: list[dict]) -> tuple[str, str]:
    items = [{"id": s["id"], "A": compact(s["source_quote"]), "B": compact(s["text"])} for s in changed]
    return TRANSLATE_SYSTEM, json.dumps({"items": items}, ensure_ascii=False)


JTYPES = ("number", "operation", "reference", "condition", "omission", "addition", "repair")
JTYPE_ALIASES = {"attachment": "reference", "owner": "reference", "unit": "reference", "time": "reference",
                 "entity": "reference", "scope": "condition", "hedge": "condition", "qualification": "condition",
                 "certainty": "condition", "deletion": "omission", "inference": "addition",
                 "correction": "repair", "corrected": "repair", "quantity": "number", "value": "number"}


def _jtype(word: str) -> str:
    w = word.strip().lower()
    if w in JTYPES:
        return w
    for k, v in JTYPE_ALIASES.items():
        if k in w:
            return v
    return "other"


def parse_judge(text: str, ids: list[str]) -> dict | None:
    """{step id: set of types} for steps called DIFFERENT (empty set = SAME), or None if unreadable.
    Prefers the final JSON line; falls back to the per-step lines."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    found = None
    for m in re.finditer(r"\{\s*\"different\"\s*:\s*\{.*?\}\s*\}", text, flags=re.S):
        found = m.group()
    if found:
        try:
            obj = json.loads(found)["different"]
            out = {i: set() for i in ids}
            for k, v in obj.items():
                k = k.strip().upper()
                if k in out:
                    vals = v if isinstance(v, list) else [v]
                    out[k] = {_jtype(str(x)) for x in vals} or {"other"}
            return out
        except (ValueError, KeyError, AttributeError, TypeError):
            pass
    out, seen = {i: set() for i in ids}, set()
    for m in re.finditer(r"^\s*(S\d+)\s*:\s*(SAME|DIFFERENT)\b(.*)$", text, flags=re.M | re.I):
        sid = m.group(1).upper()
        if sid in out:
            seen.add(sid)
            if m.group(2).upper() == "DIFFERENT":
                kind = re.match(r"\s*[-:]\s*([A-Za-z ]+?)\s*(?:-|:|$)", m.group(3))
                out[sid] = {_jtype(kind.group(1)) if kind else "other"}
    return out if seen == set(ids) else None


def parse_json(text: str):
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    text = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text, flags=re.I)
    try:
        return json.loads(text)
    except ValueError:
        m = re.search(r"\{.*\}", text, flags=re.S)
        if not m:
            return None
        try:
            return json.loads(m.group())
        except ValueError:
            return None


# --------------------------------------------------------------------------------------------- model calls

OR_URL = "https://openrouter.ai/api/v1/chat/completions"


def slug(model: str) -> str:
    """File-system-safe short name: "qwen/qwen3.8-27b" -> "qwen3.8-27b"."""
    return re.sub(r"[^A-Za-z0-9.]+", "-", model.split("/")[-1])


class LLM:
    """Chat completions with an on-disk cache, from OpenRouter or from vLLM on the local GPU.

    generate(requests) takes [{"system", "user", "n", "temperature", "max_tokens", "schema"?}] and returns, for
    each request, a list of n reply strings ("" for a call that failed after retries; never cached)."""

    def __init__(self, backend: str, model: str, cache_path=None, workers: int = 6, vllm_kwargs=None):
        if backend not in ("openrouter", "vllm"):
            raise ValueError("backend must be 'openrouter' or 'vllm'")
        self.backend, self.model, self.workers = backend, model, workers
        self.cache, self.lock, self.cost = {}, threading.Lock(), 0.0
        self.cache_path = Path(cache_path) if cache_path else None
        if self.cache_path and self.cache_path.exists():
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line)
                    self.cache[row["key"]] = row["text"]
                except (ValueError, KeyError):
                    continue
        self._vllm, self._vllm_kwargs = None, vllm_kwargs or {}

    def key(self, req: dict, k: int) -> str:
        return digest([self.backend, self.model, req["system"], req["user"], req.get("temperature"), k,
                       bool(req.get("schema"))])

    def _store(self, key: str, text: str):
        if not text:
            return
        with self.lock:
            self.cache[key] = text
            if self.cache_path:
                with self.cache_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"key": key, "text": text}, ensure_ascii=False) + "\n")

    def generate(self, requests: list[dict], progress=None) -> list[list[str]]:
        todo = [(i, k) for i, r in enumerate(requests) for k in range(r.get("n", 1))
                if self.key(r, k) not in self.cache]
        if todo:
            (self._run_vllm if self.backend == "vllm" else self._run_openrouter)(requests, todo, progress)
        return [[self.cache.get(self.key(r, k), "") for k in range(r.get("n", 1))] for r in requests]

    # OpenRouter ---------------------------------------------------------------------------------------------
    def _one_openrouter(self, req: dict) -> tuple[str, float]:
        import httpx
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError("OPENROUTER_API_KEY is not set")
        body = {"model": self.model, "max_tokens": req.get("max_tokens", 800), "reasoning": {"enabled": False},
                "temperature": req.get("temperature", 0.0),
                "messages": [{"role": "system", "content": req["system"]}, {"role": "user", "content": req["user"]}]}
        if req.get("schema"):
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "out", "strict": True, "schema": req["schema"]}}
        provider = os.environ.get("TV_OR_PROVIDER")
        if provider:
            body["provider"] = {"order": [provider], "allow_fallbacks": False}
        last = "no attempt"
        for attempt in range(5):
            if attempt:
                time.sleep(min(30, 3 * 2 ** (attempt - 1)))
            try:
                r = httpx.post(OR_URL, headers={"Authorization": "Bearer " + key}, json=body, timeout=120)
                d = r.json()
            except Exception as exc:          # network, timeout, non-JSON body
                last = f"{type(exc).__name__}: {exc}"
                continue
            if r.status_code != 200 or "error" in d or not d.get("choices"):
                last = f"HTTP {r.status_code}: {str(d.get('error', d))[:200]}"
                if r.status_code in (400, 401, 402, 403, 404):
                    if req.get("schema") and r.status_code == 400 and "response_format" in body:
                        body.pop("response_format")          # provider without structured output: plain JSON
                        continue
                    break
                continue
            text = (d["choices"][0]["message"].get("content") or "").strip()
            if text:
                return text, float((d.get("usage") or {}).get("cost") or 0.0)
            last = "empty reply"
        raise RuntimeError(f"{self.model}: {last}")

    def _run_openrouter(self, requests, todo, progress):
        from concurrent.futures import ThreadPoolExecutor, as_completed
        errors = Counter()

        def work(ik):
            i, k = ik
            text, cost = self._one_openrouter(requests[i])
            self._store(self.key(requests[i], k), text)
            with self.lock:
                self.cost += cost

        with ThreadPoolExecutor(self.workers) as pool:
            futs = [pool.submit(work, ik) for ik in todo]
            for n, fut in enumerate(as_completed(futs), 1):
                try:
                    fut.result()
                except RuntimeError as exc:
                    errors[str(exc)[:120]] += 1
                if progress and n % 100 == 0:
                    progress(n, len(todo), self.cost)
        if errors:
            print(f"{sum(errors.values())} calls failed; rerun to retry them. Most common:", errors.most_common(2))

    # vLLM on the local GPU ----------------------------------------------------------------------------------
    def _run_vllm(self, requests, todo, progress):
        from vllm import LLM as VLLM, SamplingParams
        if self._vllm is None:
            self._vllm = VLLM(model=self.model, **self._vllm_kwargs)
        by_req: dict = {}
        for i, k in todo:
            by_req.setdefault(i, []).append(k)
        groups: dict = {}
        for i in by_req:
            r = requests[i]
            groups.setdefault((r.get("temperature", 0.0), r.get("max_tokens", 800)), []).append(i)
        for (temp, mx), idx in groups.items():
            n = max(len(by_req[i]) for i in idx)
            params = SamplingParams(n=n, temperature=temp, max_tokens=mx, seed=224)
            convs = [[{"role": "system", "content": requests[i]["system"]},
                      {"role": "user", "content": requests[i]["user"]}] for i in idx]
            outs = self._vllm.chat(convs, params, use_tqdm=True)
            for i, out in zip(idx, outs):
                for k, o in zip(by_req[i], out.outputs):
                    self._store(self.key(requests[i], k), o.text.strip())


# --------------------------------------------------------------------------------------------- per-extraction evidence

def llm_requests(problem: str, student: str, changed: list[dict], readings: int, translate: bool) -> list[dict]:
    js, ju = judge_prompt(problem, student, changed)
    reqs = [{"system": js, "user": ju, "n": readings, "temperature": 0.7 if readings > 1 else 0.0,
             "max_tokens": 120 * len(changed) + 300}]
    if translate:
        ts, tu = translate_prompt(changed)
        reqs.append({"system": ts, "user": tu, "n": 1, "temperature": 0.0, "max_tokens": 200 * len(changed) + 300,
                     "schema": TRANSLATE_SCHEMA})
    return reqs


def judge_features(replies: list[str], ids: list[str]) -> dict:
    """Per step: share of readable readings calling it DIFFERENT, and per-type shares."""
    parsed = [p for p in (parse_judge(r, ids) for r in replies if r) if p is not None]
    per = {}
    for sid in ids:
        if not parsed:
            per[sid] = None
            continue
        diff = [p[sid] for p in parsed]
        per[sid] = {"diff_share": sum(bool(d) for d in diff) / len(diff),
                    **{f"type_{t}": sum(t in d for d in diff) / len(diff) for t in JTYPES + ("other",)}}
    return {"valid_readings": len(parsed), "readings": len(replies), "per_step": per}


def translate_features(reply: str, changed: list[dict]) -> dict:
    obj = parse_json(reply) if reply else None
    items = {}
    if isinstance(obj, dict) and isinstance(obj.get("items"), list):
        for it in obj["items"]:
            if isinstance(it, dict) and isinstance(it.get("id"), str):
                items[it["id"].strip().upper()] = it
    per = {s["id"]: (compare_calcs(items[s["id"]].get("a"), items[s["id"]].get("b")) if s["id"] in items else None)
           for s in changed}
    return {"ok": int(bool(items)), "per_step": per}


SPAN_KEYS = ("number_lost", "number_invented", "operation_swapped", "n_numbers_lost", "n_numbers_invented",
             "numbers_added_from_context", "negation_changed", "scope_words_changed", "deletion_only",
             "deleted_tokens", "inserted_tokens", "inserted_content_words", "length_ratio", "token_similarity")
CODE_KEYS = ("code_value_lost", "code_repair", "code_calc_mismatch", "code_calc_added", "code_n_quote", "code_n_text")
JUDGE_KEYS = ("diff_share",) + tuple(f"type_{t}" for t in JTYPES + ("other",))
NLI_KEYS = ("nli_entail_fwd", "nli_entail_bwd", "nli_contra_max", "nli_ft_faithful")
FEATURE_GROUPS = {
    "deterministic": [f"max_{k}" for k in SPAN_KEYS] + ["min_length_ratio", "min_token_similarity", "n_changed"],
    "code": [f"max_{k}" for k in CODE_KEYS] + ["code_ok"],
    "judge": [f"max_{k}" for k in JUDGE_KEYS] + ["mean_diff_share", "judge_unanimous_same", "judge_ok"],
    "nli": ["min_nli_entail_fwd", "min_nli_entail_bwd", "max_nli_contra_max", "min_nli_ft_faithful"],
}
ALL_FEATURES = [f for g in FEATURE_GROUPS.values() for f in g]


def extraction_features(problem: str, student: str, steps: list[dict], judge: dict | None, trans: dict | None,
                        nli: dict | None) -> tuple[dict, list[dict]]:
    """Aggregate per-span evidence into one feature row (the riskiest span decides). Returns (row, spans)."""
    changed = changed_steps(steps)
    spans = []
    for s in changed:
        sp = {"id": s["id"], **span_evidence(s["source_quote"], s["text"], student, problem)}
        j = (judge or {}).get("per_step", {}).get(s["id"]) if judge else None
        sp.update({k: (j[k] if j else math.nan) for k in JUDGE_KEYS})
        c = (trans or {}).get("per_step", {}).get(s["id"]) if trans else None
        sp.update({k: (c[k] if c else math.nan) for k in CODE_KEYS})
        n = (nli or {}).get(s["id"]) if nli else None
        sp.update({k: (n.get(k, math.nan) if n else math.nan) for k in NLI_KEYS})
        spans.append(sp)

    def agg(fn, key):
        vals = [sp[key] for sp in spans if not (isinstance(sp[key], float) and math.isnan(sp[key]))]
        return fn(vals) if vals else math.nan

    row = {"n_changed": len(spans)}
    for k in SPAN_KEYS + CODE_KEYS + JUDGE_KEYS:
        row[f"max_{k}"] = agg(max, k)
    row["min_length_ratio"] = agg(min, "length_ratio")
    row["min_token_similarity"] = agg(min, "token_similarity")
    row["mean_diff_share"] = agg(lambda v: sum(v) / len(v), "diff_share")
    row["judge_unanimous_same"] = float(row["max_diff_share"] == 0) if not math.isnan(row["max_diff_share"]) else math.nan
    row["judge_ok"] = float(bool(judge and judge.get("valid_readings")))
    row["code_ok"] = float(bool(trans and trans.get("ok")))
    row["min_nli_entail_fwd"] = agg(min, "nli_entail_fwd")
    row["min_nli_entail_bwd"] = agg(min, "nli_entail_bwd")
    row["max_nli_contra_max"] = agg(max, "nli_contra_max")
    row["min_nli_ft_faithful"] = agg(min, "nli_ft_faithful")
    return row, spans


def fired_rules(spans: list[dict], enabled) -> list[str]:
    return sorted({r for sp in spans for r in enabled if sp.get(r)})


def risky_step(spans: list[dict]) -> str | None:
    def risk(sp):
        r = sum(sp.get(k, 0) or 0 for k in RULES) * 2
        for k in ("diff_share",):
            v = sp.get(k)
            r += 0 if v is None or (isinstance(v, float) and math.isnan(v)) else v
        v = sp.get("nli_ft_faithful")
        r += 0 if v is None or (isinstance(v, float) and math.isnan(v)) else (1 - v) * 0.5
        return r
    return max(spans, key=risk)["id"] if spans else None


# --------------------------------------------------------------------------------------------- NLI scoring

class NLIScorer:
    """Zero-shot and fine-tuned NLI cross-encoders over (quote, text) pairs in both directions."""

    def __init__(self, zero_dir=None, ft_dir=None, device=None, max_length=256, batch=32):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.max_length, self.batch = max_length, batch
        self.models = {}
        for name, path in (("zero", zero_dir), ("ft", ft_dir)):
            if path:
                tok = AutoTokenizer.from_pretrained(path)
                model = AutoModelForSequenceClassification.from_pretrained(path).to(self.device).eval()
                self.models[name] = (tok, model, entail_index(model.config), contra_index(model.config))

    def _logits(self, name, pairs):
        tok, model, _, _ = self.models[name]
        out = []
        for i in range(0, len(pairs), self.batch):
            chunk = pairs[i:i + self.batch]
            enc = tok([a for a, _ in chunk], [b for _, b in chunk], truncation=True, max_length=self.max_length,
                      padding=True, return_tensors="pt").to(self.device)
            with self.torch.inference_mode():
                out.append(model(**enc).logits.float().cpu())
        return self.torch.cat(out) if out else self.torch.zeros((0, 3))

    def score(self, spans: list[tuple[str, str]]) -> list[dict]:
        """spans: [(quote, text)] -> [{nli_entail_fwd, nli_entail_bwd, nli_contra_max, nli_ft_faithful}]"""
        if not spans:
            return []
        fwd = [(q, t) for q, t in spans]
        bwd = [(t, q) for q, t in spans]
        res = [dict() for _ in spans]
        if "zero" in self.models:
            _, _, e, c = self.models["zero"]
            pf, pb = (self._logits("zero", x).softmax(-1) for x in (fwd, bwd))
            for i in range(len(spans)):
                res[i].update(nli_entail_fwd=float(pf[i, e]), nli_entail_bwd=float(pb[i, e]),
                              nli_contra_max=float(max(pf[i, c], pb[i, c])))
        if "ft" in self.models:
            _, _, e, _ = self.models["ft"]
            mf, mb = (binary_margin(self.torch, self._logits("ft", x), e) for x in (fwd, bwd))
            for i in range(len(spans)):
                res[i]["nli_ft_faithful"] = float(((mf[i] + mb[i]) / 2).sigmoid())
        return res


def _label_index(config, word):
    for k, v in (getattr(config, "label2id", None) or {}).items():
        if word in str(k).lower():
            return int(v)
    for k, v in (getattr(config, "id2label", None) or {}).items():
        if word in str(v).lower():
            return int(k)
    raise ValueError(f"The NLI model has no {word} label")


def entail_index(config):
    return _label_index(config, "entail")


def contra_index(config):
    return _label_index(config, "contradict")


def binary_margin(torch, logits, entail_id):
    other = [i for i in range(logits.shape[-1]) if i != entail_id]
    return logits[:, entail_id] - torch.logsumexp(logits[:, other], dim=-1)


# --------------------------------------------------------------------------------------------- decision

def decide(score: float, policy: dict) -> str:
    if score >= policy["approve_threshold"]:
        return "FAITHFUL"
    if score < policy["reject_threshold"]:
        return "UNFAITHFUL"
    return "AMBIGUOUS"


def matrix(rows: list[dict], columns: list[str]):
    import numpy as np
    x = np.array([[float(r.get(c, math.nan)) for c in columns] for r in rows], dtype=float)
    return x


# --------------------------------------------------------------------------------------------- bundle runtime

class FidelityVerifier:
    """Load with FidelityVerifier.load(folder). predict() needs OPENROUTER_API_KEY when the bundle's judge runs on
    OpenRouter (the default); without a judge it raises RuntimeError, which the controller records as
    'fidelity unavailable' and treats as not accepted."""

    def __init__(self, folder: Path, policy: dict, combiner, nli):
        self.folder, self.policy, self.combiner, self.nli = folder, policy, combiner, nli
        self._llms = {}

    @classmethod
    def load(cls, directory, device=None):
        import joblib
        folder = Path(directory)
        policy = json.loads((folder / "policy.json").read_text(encoding="utf-8"))
        combiner = joblib.load(folder / "combiner.joblib") if policy.get("combiner") else None
        nli = None
        if policy.get("uses_nli"):
            nli = NLIScorer(folder / "nli_zero" if (folder / "nli_zero").is_dir() else None,
                            folder / "nli_ft" if (folder / "nli_ft").is_dir() else None, device=device)
        return cls(folder, policy, combiner, nli)

    def _llm(self, role: str) -> LLM:
        """TV_FIDELITY_BACKEND overrides the backend; TV_FIDELITY_CACHE_DIR reuses a reply cache (the notebook's
        round-trip check sets it so the exported bundle can be compared with the training scores)."""
        cfg = self.policy[role]
        backend = os.environ.get("TV_FIDELITY_BACKEND", cfg["backend"])
        model = cfg["model"] if backend == cfg["backend"] else cfg.get("openrouter_model", cfg["model"])
        if (backend, model) not in self._llms:
            cache_dir = os.environ.get("TV_FIDELITY_CACHE_DIR")
            cache = Path(cache_dir) / f"{backend}__{slug(model)}.jsonl" if cache_dir else None
            self._llms[(backend, model)] = LLM(backend, model, cache, workers=4,
                                               vllm_kwargs=self.policy.get("vllm_kwargs"))
        return self._llms[(backend, model)]

    def predict(self, problem: str, student: str, extraction) -> dict:
        steps = parse_steps(extraction)
        changed = changed_steps(steps)
        pol = self.policy
        base = {"threshold": pol["approve_threshold"], "reject_threshold": pol["reject_threshold"],
                "version": VERSION}
        if not changed:
            return {**base, "label": "FAITHFUL", "decision_score": 1.0, "risky_step": None,
                    "reasons": ["every step copies the student's words"], "spans": []}
        _, spans = extraction_features(problem, student, steps, None, None, None)
        rules = fired_rules(spans, pol["enabled_rules"])
        if rules:
            return {**base, "label": "UNFAITHFUL", "decision_score": 0.0, "risky_step": risky_step(spans),
                    "reasons": [f"rule: {r}" for r in rules], "spans": spans}
        judge = trans = None
        reqs = llm_requests(problem, student, changed, pol["judge_readings"], True)
        if pol.get("uses_judge"):
            judge = judge_features(self._llm("judge").generate(reqs[:1])[0], [s["id"] for s in changed])
            if not judge["valid_readings"]:
                raise RuntimeError("The difference finder gave no readable reading")
        if pol.get("uses_code"):
            trans = translate_features(self._llm("translator").generate(reqs[1:])[0][0], changed)
        nli = None
        if self.nli is not None:
            scored = self.nli.score([(s["source_quote"], s["text"]) for s in changed])
            nli = {s["id"]: v for s, v in zip(changed, scored)}
        row, spans = extraction_features(problem, student, steps, judge, trans, nli)
        x = matrix([row], pol["features"])
        score = float(self.combiner.predict_proba(x)[0, 1])
        reasons = []
        for sp in spans:
            if (sp.get("diff_share") or 0) >= 0.5:
                kinds = [t for t in JTYPES if (sp.get(f"type_{t}") or 0) >= 0.5]
                reasons.append(f"{sp['id']}: difference finder says DIFFERENT ({', '.join(kinds) or 'other'})")
            if sp.get("code_repair") == 1:
                reasons.append(f"{sp['id']}: the extraction corrects a result the student wrote")
        label = decide(score, pol)
        if pol.get("judge_veto") and label == "FAITHFUL" and row.get("max_diff_share") == 1.0:
            # Opt-in (policy.json "judge_veto": true): never approve a rewrite when every reading of the difference
            # finder called one of its steps DIFFERENT. Found post hoc in run b66a1f7e3a36be94: the combiner
            # overrode a unanimous judge on 23 of its 40 test false approvals.
            label = "UNFAITHFUL"
            reasons.append("veto: every difference-finder reading called a step DIFFERENT")
        return {**base, "label": label, "decision_score": score, "risky_step": risky_step(spans),
                "reasons": reasons, "spans": spans}

    def predict_batch(self, records: list[dict]) -> list[dict]:
        return [self.predict(r["problem"], r["student"], r.get("candidate_steps") or r.get("extraction"))
                for r in records]
