"""Stage 2 and 3: SymPy checker and deterministic rationale. No LLM anywhere in this file.

Semantics (docs/rubric.md section 2):
- A claim is evaluated with its dependencies substituted by their STATED values (what the tutor
  said), so a step that is consistent with an earlier slip is `follows_from_error`, not `incorrect`.
- `correct` requires the relation to hold AND every dependency to be correct.
"""
from __future__ import annotations
import re
from typing import Optional
import sympy as sp
from sympy.parsing.sympy_parser import parse_expr, standard_transformations, rationalize, convert_xor
from .schema import Extraction, Claim, Formal, Rationale, Unresolved

_T = standard_transformations + (rationalize, convert_xor)
_REL = {"=": sp.Eq, "!=": sp.Ne, "<": sp.Lt, ">": sp.Gt, "<=": sp.Le, ">=": sp.Ge}


class ParseError(ValueError):
    pass


def parse(s: str) -> sp.Expr:
    s = s.strip().replace("×", "*").replace("÷", "/").replace("−", "-")
    s = re.sub(r"\bmod\b", "%", s)
    try:
        return parse_expr(s, transformations=_T, evaluate=False)
    except Exception as e:  # SyntaxError, TokenError, TypeError...
        raise ParseError(f"cannot parse {s!r}: {e}") from None


def _decimals(s: str) -> int:
    m = re.search(r"\.(\d+)", s)
    return len(m.group(1)) if m else 0


def _fmt(x) -> str:
    x = sp.nsimplify(x) if x.is_number else x
    return str(x)


def check(ex: Extraction) -> Extraction:
    """Fill status and rationale on every claim, in order. Returns the same object."""
    stated: dict[str, tuple[sp.Expr, sp.Expr]] = {}  # id -> (lhs, rhs) as the tutor stated
    for q in ex.board.quantities:
        try:
            stated[q.id] = (sp.Symbol(q.name), parse(q.value))
        except ParseError:
            pass
    status: dict[str, str] = {}

    for c in ex.claims:
        if c.kind == "method":
            c.status = None  # not checked in v1
            continue
        if c.unresolved is not None or c.formal is None:
            c.status = "unresolved"
            if c.unresolved is None:
                c.unresolved = Unresolved(reason="unparseable", missing="no formal claim was produced")
            c.rationale = Rationale(pivot=f"unresolved ({c.unresolved.reason}): {c.unresolved.missing}")
            continue
        _check_one(c, stated, status)
        status[c.id] = c.status
        if c.formal is not None and c.status != "unresolved":
            try:
                stated[c.id] = (parse(c.formal.lhs), parse(c.formal.rhs))
            except ParseError:
                pass
    return ex


def _check_one(c: Claim, stated: dict, status: dict) -> None:
    try:
        lhs, rhs = parse(c.formal.lhs), parse(c.formal.rhs)
    except ParseError as e:
        c.status = "unresolved"
        c.unresolved = Unresolved(reason="unparseable", missing=str(e))
        c.rationale = Rationale(pivot=str(e))
        return

    missing = [d for d in c.depends_on if d not in stated]
    if missing:
        c.status = "unresolved"
        c.unresolved = Unresolved(reason="missing_referent", missing=f"depends on {missing} which has no value")
        c.rationale = Rationale(pivot=c.unresolved.missing)
        return

    # Substitute dependencies by their stated values. Symbol-valued deps are assignments;
    # expression-valued deps replace structurally matching sub-expressions.
    eqs = []
    for d in c.depends_on:
        dl, dr = stated[d]
        if dl.is_Symbol:
            lhs, rhs = lhs.subs(dl, dr), rhs.subs(dl, dr)
        else:
            lhs, rhs = lhs.subs(dl, dr), rhs.subs(dl, dr)
            eqs.append(sp.Eq(dl, dr))
    free = (lhs.free_symbols | rhs.free_symbols)
    if free and eqs:
        sol = sp.solve(eqs, list(free), dict=True)
        if len(sol) == 1:
            lhs, rhs = lhs.subs(sol[0]), rhs.subs(sol[0])
            free = lhs.free_symbols | rhs.free_symbols
    if free and c.kind == "given":
        # A given that introduces variables ("2x + 3 = 13") is a constraint from the problem,
        # accepted as stated so later claims can be solved against it.
        c.status = "correct"
        c.rationale = None
        return
    if free:
        c.status = "unresolved"
        c.unresolved = Unresolved(reason="missing_referent", missing=f"unknown value for {sorted(map(str, free))}")
        c.rationale = Rationale(pivot=c.unresolved.missing)
        return

    L, R = sp.simplify(lhs), sp.simplify(rhs)
    if c.approximate and c.formal.rel == "=":
        tol = sp.Rational(5, 10 ** (_decimals(c.formal.rhs) + 1))
        holds = bool(abs(L - R) <= tol)
    else:
        holds = bool(_REL[c.formal.rel](L, R))

    bad_dep = next((d for d in c.depends_on if status.get(d) in ("incorrect", "follows_from_error")), None)
    if holds and bad_dep is None:
        c.status = "correct"
        c.rationale = None
    elif holds:
        c.status = "follows_from_error"
        c.rationale = Rationale(computed=_fmt(L), stated=_fmt(R), because_of=bad_dep,
                                pivot=f"consistent with its inputs, but depends on {bad_dep} which is wrong")
    else:
        c.status = "incorrect"
        if c.formal.rel == "=":
            pivot = f"{c.formal.lhs} evaluates to {_fmt(L)}, not {c.formal.rhs}"
        else:
            pivot = f"{c.formal.lhs} {c.formal.rel} {c.formal.rhs} is false ({_fmt(L)} vs {_fmt(R)})"
        c.rationale = Rationale(computed=_fmt(L), stated=_fmt(R), because_of=None, pivot=pivot)


def summarize(ex: Extraction) -> str:
    lines = []
    for c in ex.claims:
        f = f"{c.formal.lhs} {c.formal.rel} {c.formal.rhs}" if c.formal else "(method)"
        line = f"{c.id:4s} {str(c.status or '-'):19s} {c.kind:12s} {f}"
        if c.rationale:
            line += f"\n       -> {c.rationale.pivot}"
        line += f"\n       \"{c.span}\""
        lines.append(line)
    return "\n".join(lines)
