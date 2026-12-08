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
import json, os, re, time
from fractions import Fraction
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


def call(model, system, user, schema, max_tokens=1500, timeout=60):
    body = {"model": model, "max_tokens": max_tokens, "temperature": 0, "reasoning": {"enabled": False},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "out", "strict": True, "schema": schema}},
            "provider": {"require_parameters": True}}
    headers = {"Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"]}
    last = None
    for attempt in range(4):
        if attempt:
            time.sleep(3 * attempt)
        try:
            r = httpx.post(OR_URL, headers=headers, json=body, timeout=timeout); d = r.json()
            text = d["choices"][0]["message"]["content"]
            out = json.loads(re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text.strip(), flags=re.I))
            return out, (d.get("usage") or {}).get("cost") or 0
        except Exception as e:  # network, bad JSON, missing choices: try again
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


def close(a, b):
    """Two final answers are the same number (exact arithmetic on our side, so the margin is tiny)."""
    try:
        a, b = float(a), float(b)
    except (TypeError, ValueError):
        return False
    return abs(a - b) <= max(0.011, 2e-4 * abs(b))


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


def last_number(text):
    x = re.findall(NUM, text)
    return Fraction(x[-1].replace(",", "").rstrip(".")) if x else None


def link_numbers(expr, earlier, problem_nums):
    """Replace a bare number with the name of the most recent earlier result that has that value, unless the
    number also appears in the problem (then it may be the problem's own number, so it stays)."""
    def sub(m):
        try:
            v = Fraction(m.group(0).replace(",", ""))
        except ValueError:
            return m.group(0)
        if v in problem_nums:
            return m.group(0)
        for name, val in reversed(earlier):
            if val is not None and close(val, v) and abs(float(val) - float(v)) < 1e-9:
                return f" {name} "
        return m.group(0)
    return re.sub(r"(?<![A-Za-z_0-9.])\d[\d,]*(?:\.\d+)?(?![A-Za-z_0-9])", sub, expr)


def normalize(program, n_steps, problem="", step_texts=None, student=""):
    """Model output -> ({step: [calc]}, answer name, notes). Formulas that cannot be read (letter unknowns,
    equations) are dropped and counted, not fatal: an algebra set-up step simply has no formula."""
    steps = {k: [] for k in range(1, n_steps + 1)}
    seen, earlier, dropped = set(), [], 0
    problem_nums = numbers_in(problem)
    for st in program.get("steps", []):
        k = st.get("step")
        if k not in steps:
            continue
        for c in st.get("calcs", []):
            base = ident(c["name"]); n = base
            if n in seen:  # a quantity recomputed under the same name: the later one wins downstream
                n = f"{base}_{k}"
                while n in seen:
                    n += "b"
            expr = link_numbers(str(c["expr"]), earlier, problem_nums)
            try:
                parse(expr, {e[0] for e in earlier} | seen)
            except ValueError:
                dropped += 1
                continue
            seen.add(n); seen.add(base)
            steps[k].append({"name": n, "orig": base, "expr": expr, "value": c.get("value")})
            earlier.append((n, c.get("value")))
    # A step that only states an earlier result ("So there are 5 kitchens") gets a formula that restates it, so a
    # repair can be placed on that step too. Done in code, because the small model does it inconsistently.
    if step_texts:
        for k in sorted(steps):
            if steps[k] or k - 1 >= len(step_texts):
                continue
            found = re.findall(NUM, step_texts[k - 1])
            if not found:
                continue
            v = Fraction(found[-1].replace(",", "").rstrip("."))
            before = [(n, val) for j in sorted(steps) if j < k for c in steps[j] for n, val in [(c["name"], c["value"])]]
            hit = [n for n, val in before if val is not None and abs(float(val) - float(v)) < 1e-9]
            if hit:
                name = f"stated_{k}"
                steps[k].append({"name": name, "orig": name, "expr": hit[-1], "value": float(v), "restated": True})
    # The answer is whichever formula holds the student's own final number (the last number they wrote).
    allc = [(c["name"], c["value"]) for j in sorted(steps) for c in steps[j]]
    answer = ident(program.get("answer", ""))
    final = last_number(student) if student else None
    hit = [n for n, v in allc if final is not None and v is not None and close(v, final)]
    if hit:
        answer = hit[-1]
    elif answer not in {n for n, _ in allc} and allc:
        answer = allc[-1][0]
    return steps, answer, {"dropped": dropped}


def literal_numbers(expr):
    return {Fraction(x.replace(",", "")) for x in re.findall(r"(?<![A-Za-z_])\d[\d,]*(?:\.\d+)?", str(expr))}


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
            if c["value"] is None or val.free_symbols:
                problems.append((k, c["name"], f"{c['expr']} cannot be evaluated"))
            elif not same(val, c["value"]):
                as_frac = lambda x: Fraction(str(x)).limit_denominator(10 ** 6)
                grounded = (as_frac(c["value"]) in text_nums and literal_numbers(c["expr"]) <= text_nums
                            and all(env.get(u) is not None and as_frac(env[u]) in text_nums for u in used))
                arithmetic.append((k, c["name"], f"{c['expr']} gives {float(val):g}, student wrote {c['value']}", grounded))
            env[c["name"]] = c["value"]; alias[c["orig"]] = c["name"]
    final = last_number(student)
    ans = alias.get(answer, answer)
    ans_ok = ans in env and final is not None and env[ans] is not None and close(env[ans], final)
    return {"ok": n > 0 and not problems and not arithmetic and ans_ok, "n_calcs": n, "problems": problems,
            "arithmetic": arithmetic, "answer_ok": ans_ok, "answer_name": ans}


def arithmetic_certificate(steps, answer_name, rp, student, key_answer):
    """Code-only proof of a calculation slip. Holds when the student's FORMULAS, computed correctly, give the
    answer key's final answer, but the student's own final number does not: then the first step whose written
    result differs from its own written formula is the first wrong step. Returns that step number or None."""
    final = last_number(student)
    if final is None or key_answer is None or close(final, key_answer) or rp["problems"]:
        return None
    try:
        value, _ = run(steps, answer_name)
    except ValueError:
        return None
    if not close(value, key_answer) or not rp["arithmetic"]:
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


def influencers(steps, answer_name, k, swap=None):
    """Results from steps before k that the final answer depends on: nudge each one and see if the answer moves."""
    ref, _ = run(steps, answer_name, k if swap else None, swap)
    out = set()
    for j in sorted(steps):
        if j >= k:
            break
        for c in steps[j]:
            try:
                moved = run(steps, answer_name, k if swap else None, swap, bump=c["name"])[0] != ref
            except ValueError:
                moved = True
            if moved:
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
      2. every earlier result that fed the student's final answer still feeds the repaired answer (so the repair
         cannot hide an earlier mistake by recomputing from scratch);
      3. re-running the student's own later formulas on the repaired step gives the answer key's final answer,
         which the student's original formulas did not."""
    try:
        base, _ = run(steps, answer_name)
        val, _ = run(steps, answer_name, j, swap)
        if close(base, key_answer):
            return False, "the student's formulas already give the key's answer"
        if not close(val, key_answer):
            return False, f"still gives {float(val):g}, key says {float(key_answer):g}"
        if not influencers(steps, answer_name, j) <= influencers(steps, answer_name, j, swap):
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


def translate(problem, step_texts, model):  # returns raw model JSON
    numbered = "\n".join(f"Step {n}: {' '.join(s.split())}" for n, s in enumerate(step_texts, 1))
    out, cost = call(model, TRANSLATE_SYSTEM, f"PROBLEM\n{problem.strip()}\n\nSTUDENT'S STEPS\n{numbered}",
                     PROGRAM_SCHEMA, max_tokens=120 * len(step_texts) + 600)
    return out, cost


def propose_fix(problem, key, steps, step_texts, answer_name, k, model, why="", feedback=""):
    user = (f"PROBLEM\n{problem.strip()}\n\nANSWER KEY (one correct solution)\n{key.strip()}\n\n"
            f"STUDENT'S STEPS AND FORMULAS\n{show_program(steps, step_texts)}\n\n"
            f"The student's final answer is the quantity named {answer_name}.\n"
            f"REVIEWER'S HINT: Step {k} looks like the first wrong step." + (f" Reason: {why}" if why else "")
            + (f"\n\nA first attempt was checked by running it and rejected: {feedback}\nGive a different repair."
               if feedback else ""))
    return call(model, FIX_SYSTEM, user, FIX_SCHEMA, max_tokens=500)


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


def code_check(problem, answer_key, steps, top, why="", translator=TRANSLATOR, fixer=FIXER):
    """Translate -> replay -> one-step repair -> certify, for the step the readings named (1-based `top`).

    Returns {"backed": bool, "repair_step", "slip_step", "unit_end", "note", "cost_usd"}. backed is True when a
    certified repair or a calculation slip sits at the suspected step (see near()). Never raises on a bad model
    reply: an unusable translation simply means not backed.
    """
    student = " ".join(steps)
    out = dict(backed=False, repair_step=None, slip_step=None, unit_end=None, note=None, cost_usd=0.0)
    try:
        prog, cost = translate(problem, steps, translator); out["cost_usd"] += cost
        formulas, answer, _ = normalize(prog, len(steps), problem, steps, student)
        rp = replay(formulas, answer, steps, student)
        key_answer = last_number(answer_key)
        out["unit_end"] = unit_end(formulas, top)
        out["slip_step"] = arithmetic_certificate(formulas, rp["answer_name"], rp, student, key_answer)
        usable = bool(rp["answer_ok"] and not rp["problems"])   # the formulas must reproduce the student's own answer
        feedback = ""
        for _ in range(2 if usable else 1):
            if key_answer is None:
                break
            fix, cost = propose_fix(problem, answer_key, formulas, steps, rp["answer_name"], top, fixer, why, feedback)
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
                if ok or out["note"].startswith("the student"):
                    break
            feedback = f"{json.dumps(fix.get('calcs'))} -> {out['note']}"
    except (RuntimeError, ValueError, KeyError, TypeError) as e:
        out["note"] = f"{type(e).__name__}: {str(e)[:120]}"
    out["backed"] = near(top, out["unit_end"], out["repair_step"]) or near(top, out["unit_end"], out["slip_step"])
    return out
