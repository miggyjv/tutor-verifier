"""Code checks on a correction: the model translates, code checks.

  translate()               a small model rewrites each student step as named formulas (schema-constrained JSON)
  replay()                  SymPy re-runs the formulas; they must reproduce the numbers the student wrote
  arithmetic_certificate()  a step whose written result differs from its own written formula (a calculation slip)
  propose_fix()             a model rewrites ONE step's formulas so that step is right
  certify()                 SymPy swaps that one step in, re-runs the student's own later formulas, and checks the
                            result against the answer key's FINAL answer (the only part of the key that does not
                            depend on the route)
  code_check()              all of the above for one suspected step

Nothing here compares the student's intermediate numbers with the answer key's. Used by v3.py to tag a correction
as backed by code or resting on the model alone.
"""
from __future__ import annotations
import json, math, os, re, time
from fractions import Fraction
from typing import NamedTuple
import httpx
import sympy as sp

OR_URL = "https://openrouter.ai/api/v1/chat/completions"
NUM = r"\d[\d,]*(?:\.\d+)?"

CALC = {"type": "object", "properties": {"name": {"type": "string"}, "expr": {"type": "string"},
                                          "value": {"type": "number"}},
        "required": ["name", "expr", "value"], "additionalProperties": False}
PROGRAM_SCHEMA = {"type": "object", "properties": {
    "steps": {"type": "array", "items": {"type": "object", "properties": {
        "step": {"type": "integer"}, "calcs": {"type": "array", "items": CALC}},
        "required": ["step", "calcs"], "additionalProperties": False}},
    "answer": {"type": "string"}}, "required": ["steps", "answer"], "additionalProperties": False}
FIX_SCHEMA = {"type": "object", "properties": {
    "step": {"type": "integer"},
    "calcs": {"type": "array", "items": {"type": "object", "properties": {
        "name": {"type": "string"}, "expr": {"type": "string"}},
        "required": ["name", "expr"], "additionalProperties": False}}},
    "required": ["step", "calcs"], "additionalProperties": False}

TRANSLATE_SYSTEM = """You turn a student's written math solution into formulas, one step at a time. You do not judge it.

You get the problem and the student's numbered steps. For each step, list the calculations the student does in
that step, in order. Each calculation has:
  name   a short snake_case name for the quantity (letters, digits, underscores), unique in the solution
  expr   the arithmetic the student did: numbers, + - * / and parentheses, and names from EARLIER calculations
  value  the number the student wrote as the result

Rules:
- Copy the student's numbers exactly, including wrong ones. Never fix, complete or improve anything.
- When a number in a step is the result of an earlier calculation, write that calculation's NAME in expr, not
  the number. Only numbers that come straight from the problem (or plain facts like 60 minutes) stay as numbers.
- A step that only restates the problem or explains has an empty list. A step that only states a result
  ("So the answer is 23") gets one calculation whose expr is the earlier name it restates.
- Never put a letter unknown like x in expr. If the student sets up or rearranges an equation, skip that step;
  where the student gets a number out of it, write the arithmetic that gives the number (from 2x + 6 = 30 the
  step "x = 12" becomes expr "(30 - 6) / 2", value 12). Write 40% as 40/100.
- Include every step number, in order.
- "answer" is the NAME (not the number) of the calculation that holds the student's final answer.

Example
Step 1: Sam works 4 x 5 = 20 hours.
Step 2: At $3 an hour that is 20 + 3 = 23 dollars.
Step 3: So Sam earns $23.
{"steps": [{"step": 1, "calcs": [{"name": "hours", "expr": "4 * 5", "value": 20}]},
           {"step": 2, "calcs": [{"name": "pay", "expr": "hours + 3", "value": 23}]},
           {"step": 3, "calcs": [{"name": "final", "expr": "pay", "value": 23}]}],
 "answer": "final"}
Return JSON only."""

FIX_SYSTEM = """You are a math tutor. A student's solution was turned into named formulas, step by step, and the
student's final answer is wrong. Repair it by changing the formulas of exactly ONE step: the earliest step whose
formulas have to change for the solution to be right.

Your formulas will be swapped in for that step, and the student's own later formulas will then be re-run on your
corrected values. The result must equal the answer key's final answer.

Rules:
- "step" is the number of the one step you change. It must be a step that has formulas.
- Keep every name that step defines. Each formula is arithmetic over numbers from the problem and names defined
  in EARLIER steps (or earlier in the same step).
- Keep using the earlier results the student used; change the operation or the problem number that is wrong.
  Do not recompute earlier work from scratch, and do not touch any other step.
- A reviewer's suspicion is given as a hint. A step with no formulas cannot be changed: if the suspected step
  has none, the mistake it describes shows up in the formulas of a later step; change that one.
- If no single step can repair the solution, return "step": 0 and an empty list.
Return JSON only."""


def call(model, system, user, schema, max_tokens=1500, timeout=60, attempts=2, deadline=None):
    """One schema-constrained call -> (dict, cost). deadline (time.monotonic() value) caps the total wait: a call
    is not started, and is not allowed to run, past it."""
    body = {"model": model, "max_tokens": max_tokens, "temperature": 0, "reasoning": {"enabled": False},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "out", "strict": True, "schema": schema}},
            "provider": {"require_parameters": True}}
    headers = {"Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"]}
    last = None
    for attempt in range(attempts):
        if attempt:
            time.sleep(2)
        left = timeout if deadline is None else min(timeout, deadline - time.monotonic())
        if left <= 1:
            raise RuntimeError(f"ran out of time waiting for {model}" + (f" ({last})" if last else ""))
        try:
            r = httpx.post(OR_URL, headers=headers, json=body, timeout=left); d = r.json()
            text = d["choices"][0]["message"]["content"]
            out = json.loads(re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text.strip(), flags=re.I))
            if not isinstance(out, dict):
                raise ValueError("reply is not a JSON object")
            return out, (d.get("usage") or {}).get("cost") or 0
        except Exception as e:  # network, timeout, bad JSON, missing choices: try again
            last = f"{type(e).__name__}: {str(e)[:120]}"
    raise RuntimeError(f"no usable reply from {model}: {last}")


# ---------------------------------------------------------------- formulas

def ident(name):
    n = re.sub(r"\W+", "_", str(name)).strip("_").lower()
    return ("q_" + n) if (not n or n[0].isdigit()) else n


MAX_EXPR, MAX_POWER, MAX_POWERS, MAX_VALUE = 300, 10, 2, 10 ** 30
TOKEN = re.compile(r"\s*(?:(\d[\d,]*(?:\.\d+)?|\.\d+)|([A-Za-z_][A-Za-z0-9_]*)|(\*\*|[-+*/()^%×÷]))")


def parse(expr, names):
    """Arithmetic over numbers and known names -> SymPy expression. Raises ValueError on anything else.

    The text comes from a model that read the student's words, so it is treated as untrusted: only numbers, known
    names and + - * / ( ) % ^ get through, formulas are short, and a power must be a small whole number written
    out, at most two per formula (9^9^9 would otherwise ask for a number with hundreds of millions of digits)."""
    s = str(expr).replace("$", "").replace("\\times", "*").replace("\\div", "/").strip()
    if len(s) > MAX_EXPR:
        raise ValueError("formula too long")
    out, pos = [], 0
    while pos < len(s):
        m = TOKEN.match(s, pos)
        if not m or m.end() == pos:
            if not s[pos:].strip():
                break
            raise ValueError(f"cannot read {s[pos:pos + 12]!r}")
        num, name, op = m.groups(); pos = m.end()
        if num:
            out.append(f"Rational('{num.replace(',', '')}')")
        elif name:
            n = ident(name)
            if n == "x" and out and out[-1].startswith("Rational") :  # "3 x 4" written with a letter x
                out.append("*"); continue
            if n not in names:
                raise ValueError(f"unknown name {name!r}")
            out.append(f"Symbol('{n}')")
        else:
            out.append({"^": "**", "×": "*", "÷": "/", "%": "/Rational(100)"}.get(op, op))
    if out.count("**") > MAX_POWERS:
        raise ValueError("too many powers")
    for i, tok in enumerate(out):
        if tok == "**":
            m = re.fullmatch(r"Rational\('(\d+)'\)", out[i + 1]) if i + 1 < len(out) else None
            if not m or int(m.group(1)) > MAX_POWER or (i + 2 < len(out) and out[i + 2] == "**"):
                raise ValueError("power must be a small whole number")
    try:
        return eval(" ".join(out), {"__builtins__": {}}, {"Rational": sp.Rational, "Symbol": sp.Symbol})
    except Exception as e:
        raise ValueError(f"bad arithmetic: {type(e).__name__}")


class Written(NamedTuple):
    """A number as someone wrote it. decimals = digits after the point as written; None = exact (a fraction such as
    3/4, or a value computed by code)."""
    value: Fraction
    decimals: int | None


NUMBER = re.compile(r"(\d[\d,]*(?:\.\d+)?)(?:/(\d[\d,]*(?:\.\d+)?))?")


def _negative(text, start):
    """Is the number starting at `start` written with a minus sign (and not the right side of a subtraction)?
    "= -15", "is -15", "(-15" and "-$15" are negative; "10-6", "10 - 6" and "x -5" after a number are not."""
    j = start - 1
    if j >= 0 and text[j] == "$":
        j -= 1
    if j < 0 or text[j] not in "-\u2212":
        return False
    k = j - 1
    if k < 0 or text[k] in "=({[:$":
        return True
    if not text[k].isspace():
        return False
    before = text[:k].rstrip()
    return not before or not (before[-1].isdigit() or before[-1] in ")]}")


FRAC = re.compile(r"\\[dt]?frac\s*\{\s*(\d[\d,.]*)\s*\}\s*\{\s*(\d[\d,.]*)\s*\}")


def _plain(text) -> str:
    """\\frac{3}{4} -> 3/4, so a LaTeX fraction is read as one number."""
    return FRAC.sub(r"\1/\2", str(text))


def written_numbers(text) -> list[Written]:
    """Every number in the text, with its sign, read as one value when written as a fraction (3/4)."""
    text, out = _plain(text), []
    for m in NUMBER.finditer(text):
        num = m.group(1).replace(",", "").rstrip(".")
        value, dec = Fraction(num), (len(num.split(".")[1]) if "." in num else 0)
        if m.group(2):
            den = Fraction(m.group(2).replace(",", "").rstrip("."))
            if den != 0:
                value, dec = value / den, None
        out.append(Written(-value if _negative(text, m.start()) else value, dec))
    return out


def last_written(text) -> Written | None:
    found = written_numbers(text)
    return found[-1] if found else None


def last_number(text) -> Fraction | None:
    w = last_written(text)
    return w.value if w else None


BOXED = re.compile(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}")
EQUALS = re.compile(r"=|\bequals\b|\bequal to\b", re.I)
OPERATOR = re.compile(r"\s*(?:[-+*/^\u00d7\u00f7\u2212]|\\times|\\div|\\cdot|x\s*\d)")


def _only(found):
    return found[-1] if len({w.value for w in found}) == 1 else None


def final_answer(steps: list[str]) -> Written | None:
    """The student's final answer, only when the text leaves no doubt about which number it is. Looks at the last
    step that has a number:
      - the one number inside \\boxed{...}; else
      - the number written right after the last "=" (or the word "equals"), unless an operator follows it, because
        "x = 40 / 2" has not been worked out yet; else
      - the only number in the step.
    Anything else returns None: "15 apples, 5 more than the 10 he had" does not say which number is the answer."""
    last = next((_plain(s) for s in reversed(steps) if written_numbers(s)), None)
    if last is None:
        return None
    boxed = BOXED.findall(last)
    if boxed:
        return _only(written_numbers(boxed[-1]))
    eq = list(EQUALS.finditer(last))
    if eq:
        tail = last[eq[-1].end():]
        m = NUMBER.search(tail)
        if not m or OPERATOR.match(tail, m.end()):
            return None
        return written_numbers(tail)[0]
    return _only(written_numbers(last))


def _exact(x) -> Written:
    if isinstance(x, Written):
        return x
    if isinstance(x, str):                  # text keeps the precision it was written with
        w = last_written(x)
        if w is None:
            raise ValueError("no number")
        return w
    if isinstance(x, Fraction):
        return Written(x, None)
    if isinstance(x, sp.Rational):
        return Written(Fraction(int(x.p), int(x.q)), None)
    f = float(x)
    if not math.isfinite(f):
        raise ValueError("not a finite number")
    return Written(Fraction(repr(f)), None)


def _round(v: Fraction, d: int) -> Fraction:
    unit = Fraction(1, 10 ** d)
    n = math.floor(abs(v) / unit + Fraction(1, 2))
    return (n if v >= 0 else -n) * unit


def same_answer(a, b) -> bool:
    """Are two answers the same number? Whole numbers (and two exact values) must be identical. When one side was
    written with decimals, both are rounded to the coarser written precision: 4.1666... matches 4.17, but 0.05
    does not match 0.06 and 11.67 does not match 12."""
    try:
        a, b = _exact(a), _exact(b)
    except (TypeError, ValueError, OverflowError):
        return False
    ds = [w.decimals for w in (a, b) if w.decimals is not None]
    d = min(ds) if ds else 0
    if d == 0:
        return a.value == b.value
    return _round(a.value, d) == _round(b.value, d)


def decimals(x):
    t = repr(float(x))
    return 6 if "e" in t else (0 if t.endswith(".0") else min(6, len(t.split(".")[1])))


def same(val, stated):
    """Does the computed value match what the student wrote, allowing only rounding or truncating of a longer
    decimal? 7425 vs 7455 is NOT the same; 4.1666 vs 4.17 and 11.67 vs 12 are."""
    try:
        val, stated = float(val), float(stated)
    except (TypeError, ValueError):
        return False
    if abs(val - stated) <= 1e-9 * max(1.0, abs(val)):
        return True
    d = decimals(stated)
    if abs(val - round(val, d)) < 1e-9:      # the computed value is already exact at the student's precision
        return False
    return abs(val - stated) < 10 ** -d + 1e-12


def numbers_in(text):
    return {Fraction(x.replace(",", "").rstrip(".")) for x in re.findall(NUM, text)}


def _one_quantity(names, root):
    """The most recent of `names` if they are all the same quantity (restatements of one result), else None."""
    return names[-1] if names and len({root.get(n, n) for n in names}) == 1 else None


def link_numbers(expr, earlier, problem_nums, root=None):
    """Replace a bare number with the name of the earlier result that has that value, unless the number also appears
    in the problem (then it may be the problem's own number, so it stays). Two different earlier quantities with
    the same value leave the number alone: guessing which one was meant would wire the formulas wrongly."""
    root = root or {}

    def sub(m):
        try:
            v = Fraction(m.group(0).replace(",", ""))
        except ValueError:
            return m.group(0)
        if v in problem_nums:
            return m.group(0)
        name = _one_quantity([n for n, val in earlier if val is not None and abs(float(val) - float(v)) < 1e-9], root)
        return f" {name} " if name else m.group(0)
    return re.sub(r"(?<![A-Za-z_0-9.])\d[\d,]*(?:\.\d+)?(?![A-Za-z_0-9])", sub, expr)


def normalize(program, n_steps, problem="", step_texts=None, student=""):
    """Model output -> ({step: [calc]}, answer name, notes). Formulas that cannot be read (letter unknowns,
    equations) are dropped and counted, not fatal: an algebra set-up step simply has no formula."""
    steps = {k: [] for k in range(1, n_steps + 1)}
    seen, earlier, dropped, root = set(), [], 0, {}
    problem_nums = numbers_in(problem)
    for st in program.get("steps") or []:
        k = st.get("step") if isinstance(st, dict) else None
        if k not in steps:
            continue
        for c in st.get("calcs") or []:
            base = ident(c["name"]); n = base
            if n in seen:  # a quantity recomputed under the same name: the later one wins downstream
                n = f"{base}_{k}"
                while n in seen:
                    n += "b"
            expr = link_numbers(str(c["expr"]), earlier, problem_nums, root)
            try:
                parse(expr, {e[0] for e in earlier} | seen)
            except ValueError:
                dropped += 1
                continue
            seen.add(n); seen.add(base)
            steps[k].append({"name": n, "orig": base, "expr": expr, "value": c.get("value")})
            earlier.append((n, c.get("value")))
            only = ident(expr) if re.fullmatch(r"\s*[A-Za-z_]\w*\s*", expr) else None   # "final = pay" restates pay
            root[n] = root.get(only, only) if only in {e[0] for e in earlier[:-1]} else n
    # A step that only states an earlier result ("So there are 5 kitchens") gets a formula that restates it, so a
    # repair can be placed on that step too. Done in code, because the small model does it inconsistently. Skipped
    # when two different earlier quantities have that value.
    if step_texts:
        for k in sorted(steps):
            if steps[k] or k - 1 >= len(step_texts):
                continue
            found = re.findall(NUM, step_texts[k - 1])
            if not found:
                continue
            v = Fraction(found[-1].replace(",", "").rstrip("."))
            before = [(c["name"], c["value"]) for j in sorted(steps) if j < k for c in steps[j]]
            src = _one_quantity([n for n, val in before if val is not None and abs(float(val) - float(v)) < 1e-9], root)
            if src:
                name = f"stated_{k}"
                steps[k].append({"name": name, "orig": name, "expr": src, "value": float(v), "restated": True})
                root[name] = root.get(src, src)
    # The answer is the formula that holds the student's own final number: the one the translator named if it does,
    # else the last formula with that value.
    allc = [(c["name"], c["value"]) for j in sorted(steps) for c in steps[j]]
    answer = ident(program.get("answer", ""))
    final = last_written(student) if student else None
    hit = [n for n, v in allc if final is not None and v is not None and same_answer(v, final)]
    if hit and answer not in hit:
        answer = hit[-1]
    elif not hit and answer not in {n for n, _ in allc} and allc:
        answer = allc[-1][0]
    return steps, answer, {"dropped": dropped}


def literal_numbers(expr):
    """The plain numbers written in a formula (digits that are part of a name such as day12_total do not count)."""
    return {Fraction(x.replace(",", "")) for x in re.findall(NUM, re.sub(r"[A-Za-z_]\w*", " ", str(expr)))}


def replay(steps, answer, step_texts, student):
    """Run the student's formulas on the student's own stated values.

    ok          every formula evaluates to the value the student wrote, and the program's answer is the
                student's final answer
    arithmetic  [(step, name, note, grounded)] formulas that do NOT give what the student wrote. grounded=True
                when the operands and the result are all numbers written in that step, i.e. the student wrote
                "a x b = c" with the wrong c (a calculation slip, not a translation slip)
    """
    env, alias, problems, arithmetic, n = {}, {}, [], [], 0
    for k in sorted(steps):
        text_nums = numbers_in(step_texts[k - 1]) if k - 1 < len(step_texts) else set()
        for c in steps[k]:
            n += 1
            try:
                e = parse(c["expr"], set(env) | set(alias))
            except ValueError as err:
                problems.append((k, c["name"], str(err))); env[c["name"]] = c["value"]; alias[c["orig"]] = c["name"]
                continue
            e = e.subs({sp.Symbol(a): sp.Symbol(b) for a, b in alias.items() if a != b})
            used = {str(x) for x in e.free_symbols}
            val = e.subs({sp.Symbol(a): sp.nsimplify(b, rational=True) for a, b in env.items() if b is not None})
            if c["value"] is None or val.free_symbols or not val.is_finite or not val.is_real:
                problems.append((k, c["name"], f"{c['expr']} cannot be evaluated"))
            elif not same(val, c["value"]):
                as_frac = lambda x: Fraction(str(x)).limit_denominator(10 ** 6)
                grounded = (as_frac(c["value"]) in text_nums and literal_numbers(c["expr"]) <= text_nums
                            and all(env.get(u) is not None and as_frac(env[u]) in text_nums for u in used))
                arithmetic.append((k, c["name"], f"{c['expr']} gives {float(val):g}, student wrote {c['value']}", grounded))
            env[c["name"]] = c["value"]; alias[c["orig"]] = c["name"]
    final = last_written(student)
    ans = alias.get(answer, answer)
    ans_ok = ans in env and final is not None and env[ans] is not None and same_answer(env[ans], final)
    return {"ok": n > 0 and not problems and not arithmetic and ans_ok, "n_calcs": n, "problems": problems,
            "arithmetic": arithmetic, "answer_ok": ans_ok, "answer_name": ans}


def arithmetic_certificate(steps, answer_name, rp, student, key_answer):
    """Code-only proof of a calculation slip. Holds when the student's FORMULAS, computed correctly, give the
    answer key's final answer, but the student's own final number does not: then the first step whose written
    result differs from its own written formula is the first wrong step. Returns that step number or None."""
    final = last_written(student)
    if final is None or key_answer is None or same_answer(final, key_answer) or rp["problems"]:
        return None
    try:
        value, _ = run(steps, answer_name)
    except ValueError:
        return None
    if not same_answer(value, key_answer) or not rp["arithmetic"]:
        return None
    k, _, _, grounded = rp["arithmetic"][0]
    return k if grounded else None


def run(steps, answer_name, swap_step=None, swap=None, bump=None):
    """Evaluate the whole program from scratch (values flow through the formulas, not the stated values).
    With swap_step/swap, that step's formulas are replaced first. bump names one result to nudge after it is
    computed (used to test what the answer depends on). Returns (value of the answer, env) or raises."""
    env, alias = {}, {}
    for k in sorted(steps):
        calcs = steps[k] if k != swap_step else swap
        for c in calcs:
            e = parse(c["expr"], set(env) | set(alias))
            e = e.subs({sp.Symbol(a): sp.Symbol(b) for a, b in alias.items() if a != b})
            val = e.subs({sp.Symbol(a): b for a, b in env.items()})
            if val.free_symbols:
                raise ValueError("unresolved name")
            if val.has(sp.zoo, sp.nan, sp.oo):
                raise ValueError("division by zero")
            if abs(val) > MAX_VALUE:              # keeps powers from compounding across formulas
                raise ValueError("number too large")
            if bump == c["name"]:
                val = val * sp.Rational(137, 100) + sp.Rational(11, 10)
            env[c["name"]] = val; alias[c.get("orig", c["name"])] = c["name"]
    ans = alias.get(answer_name, answer_name)
    if ans not in env:
        raise ValueError("answer name not defined")
    return env[ans], env


def _shows(value, target) -> bool:
    """Does `value` differ from the key's answer at the precision the key is written in (3 places for a key
    written as a whole number's fraction)? 60.0004 does not show against a key of 60."""
    t = _exact(target)
    d = t.decimals if t.decimals is not None else 3
    return _round(_exact(value).value, d) != _round(t.value, d)


def depends_on(steps, answer_name, k, swap=None, target=None):
    """Names of results from steps before k that the final answer depends on: nudging one (by about a third)
    changes the answer. With target (the key's final answer, which the repaired answer matches), the change has to
    show in the answer as the key writes it: a result that only enters as "+ earn / 48000" is kept in name only
    and is not a dependency."""
    ref, _ = run(steps, answer_name, k if swap else None, swap)
    out = set()
    for j in sorted(steps):
        if j >= k:
            break
        for c in steps[j]:
            try:
                moved, _ = run(steps, answer_name, k if swap else None, swap, bump=c["name"])
            except ValueError:      # the nudge breaks the run, so the answer certainly depends on it
                out.add(c["name"]); continue
            if (moved != ref) if target is None else _shows(moved, target):
                out.add(c["name"])
    return out


def resolve_fix(steps, model_step, fix_calcs):
    """Which step does the repair change? The step that defines the names it rewrites (names are unique), falling
    back to the step number the model gave. Returns (step, formulas to swap in) or (None, reason)."""
    where = {c["name"]: j for j in steps for c in steps[j]}
    canon = {}
    for j in sorted(steps):
        for c in steps[j]:
            canon.setdefault(c["orig"], c["name"])        # a name the translator reused: its first definition
    canon.update({n: n for n in where})                   # the names shown to the fixer always mean themselves
    fixed = [(canon.get(ident(c["name"]), ident(c["name"])), str(c["expr"])) for c in fix_calcs]
    hits = [where[n] for n, _ in fixed if n in where]
    j = hits[0] if hits else model_step
    if j not in steps or not steps[j]:
        return None, "the repair does not change any existing formula"
    if any(h != j for h in hits):
        return None, "the repair changes more than one step"
    new = dict(fixed)
    swap = [{"name": n, "orig": n, "expr": e} for n, e in fixed if n not in {c["name"] for c in steps[j]}]
    swap += [{"name": c["name"], "orig": c["orig"], "expr": new.get(c["name"], c["expr"])} for c in steps[j]]
    if all(new.get(c["name"], c["expr"]) == c["expr"] for c in steps[j]) and not swap[:-len(steps[j])]:
        return None, "the repair is identical to what the student wrote"
    return j, swap


def certify(steps, answer_name, j, swap, key_answer):
    """A one-step repair is certified when ALL of these hold, checked by running code:
      1. only step j's formulas change;
      2. every earlier result that fed the student's final answer still feeds the repaired answer, enough that
         changing it changes the answer as written (so the repair cannot hide an earlier mistake by recomputing
         from scratch, or by keeping the earlier result in name only);
      3. re-running the student's own later formulas on the repaired step gives the answer key's final answer
         (see same_answer), which the student's original formulas did not.
    This shows that a consistent one-step repair exists at step j. It is evidence, not proof that j is the only
    place the solution could be repaired."""
    try:
        base, _ = run(steps, answer_name)
        val, _ = run(steps, answer_name, j, swap)
        if same_answer(base, key_answer):
            return False, "the student's formulas already give the key's answer"
        if not same_answer(val, key_answer):
            return False, f"still gives {float(val):g}, key says {float(_exact(key_answer).value):g}"
        if depends_on(steps, answer_name, j) - depends_on(steps, answer_name, j, swap, key_answer):
            return False, "the repair bypasses an earlier result the answer depended on"
    except ValueError as e:
        return False, f"cannot run: {e}"
    return True, "repair reaches the key's answer"


# ---------------------------------------------------------------- model calls

def show_program(steps, step_texts):
    lines = []
    for k in sorted(steps):
        lines.append(f"Step {k}: {' '.join(step_texts[k - 1].split())}")
        for c in steps[k]:
            lines.append(f"    {c['name']} = {c['expr']}    (student wrote {c['value']})")
    return "\n".join(lines)


def translate(problem, step_texts, model, deadline=None):  # returns raw model JSON
    numbered = "\n".join(f"Step {n}: {' '.join(s.split())}" for n, s in enumerate(step_texts, 1))
    out, cost = call(model, TRANSLATE_SYSTEM, f"PROBLEM\n{problem.strip()}\n\nSTUDENT'S STEPS\n{numbered}",
                     PROGRAM_SCHEMA, max_tokens=120 * len(step_texts) + 600, deadline=deadline)
    return out, cost


def propose_fix(problem, key, steps, step_texts, answer_name, k, model, why="", feedback="", deadline=None):
    user = (f"PROBLEM\n{problem.strip()}\n\nANSWER KEY (one correct solution)\n{key.strip()}\n\n"
            f"STUDENT'S STEPS AND FORMULAS\n{show_program(steps, step_texts)}\n\n"
            f"The student's final answer is the quantity named {answer_name}.\n"
            f"REVIEWER'S HINT: Step {k} looks like the first wrong step." + (f" Reason: {why}" if why else "")
            + (f"\n\nA first attempt was checked by running it and rejected: {feedback}\nGive a different repair."
               if feedback else ""))
    return call(model, FIX_SYSTEM, user, FIX_SCHEMA, max_tokens=500, deadline=deadline)


def unit_end(steps, k):
    """A step with no formulas and the next step that has some are treated as one unit: returns the number of the
    first step at or after k that has formulas (None if there is none)."""
    return next((j for j in sorted(steps) if j >= k and steps[j]), None)


# ---------------------------------------------------------------- one call for the verifier

TRANSLATOR, FIXER = "qwen/qwen3.5-9b", "qwen/qwen3.8-27b"
PAST_UNIT = 3      # a certified step may be up to this many steps after the suspected step's unit


def near(top, unit_last, j, after=PAST_UNIT):
    """Is step j the suspected step, inside its unit (a sentence with no formula plus the next formula line), or at
    most `after` steps past it?"""
    if j is None or top is None:
        return False
    return top <= j <= max(top, unit_last or top) + after


def code_check(problem, answer_key, steps, top, why="", translator=TRANSLATOR, fixer=FIXER, budget_s=60):
    """Translate -> replay -> one-step repair -> certify, for the step the readings named (1-based `top`).

    Returns {"backed": bool, "repair_step", "slip_step", "unit_end", "note", "cost_usd"}. backed is True when a
    certified repair or a calculation slip sits at the suspected step (see near()). It is only a label, so it never
    raises and never waits longer than budget_s seconds in total: a bad reply, a slow provider or an unusable
    translation all mean not backed, with the reason in note.
    """
    student = " ".join(steps)
    out = dict(backed=False, repair_step=None, slip_step=None, unit_end=None, note=None, cost_usd=0.0)
    deadline = time.monotonic() + budget_s
    try:
        prog, cost = translate(problem, steps, translator, deadline); out["cost_usd"] += cost
        formulas, answer, _ = normalize(prog, len(steps), problem, steps, student)
        rp = replay(formulas, answer, steps, student)
        key_answer = last_written(answer_key)
        out["unit_end"] = unit_end(formulas, top)
        out["slip_step"] = arithmetic_certificate(formulas, rp["answer_name"], rp, student, key_answer)
        usable = bool(rp["answer_ok"] and not rp["problems"])   # the formulas must reproduce the student's own answer
        feedback = ""
        for _ in range(2 if usable else 1):
            if key_answer is None:
                break
            fix, cost = propose_fix(problem, answer_key, formulas, steps, rp["answer_name"], top, fixer, why,
                                    feedback, deadline)
            out["cost_usd"] += cost
            if not fix.get("calcs"):
                break
            j, swap = resolve_fix(formulas, fix.get("step"), fix["calcs"])
            if j is None:
                out["note"] = swap
            else:
                ok, out["note"] = certify(formulas, rp["answer_name"], j, swap, key_answer)
                if ok and usable:
                    out["repair_step"] = j
                elif ok:
                    out["note"] = "repair works, but the formulas do not reproduce the student's own answer"
                if ok or out["note"].startswith("the student"):
                    break
            feedback = f"{json.dumps(fix.get('calcs'))} -> {out['note']}"
    except Exception as e:      # a label must never take the verdict down with it
        out["note"] = f"{type(e).__name__}: {str(e)[:120]}"
    out["backed"] = near(top, out["unit_end"], out["repair_step"]) or near(top, out["unit_end"], out["slip_step"])
    return out
