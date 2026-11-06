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
        e = parse_expr(s, transformations=_T, evaluate=False)
    except Exception as e:  # SyntaxError, TokenError, TypeError...
        raise ParseError(f"cannot parse {s!r}: {e}") from None
    if not isinstance(e, sp.Basic) or isinstance(e, (sp.Tuple, sp.core.relational.Relational)) or isinstance(e, (tuple, list)):
        raise ParseError(f"{s!r} is not a single expression")
    return e


def _decimals(s: str) -> int:
    m = re.search(r"\.(\d+)", s)
    return len(m.group(1)) if m else 0


def _fmt(x) -> str:
    x = sp.nsimplify(x) if x.is_number else x
    return str(x)


_RELRE = re.compile(r"(<=|>=|!=|=|<|>)")


def _split_relation(s: str) -> Optional[tuple[str, str, str]]:
    """'4*x + 3 = 19' -> ('4*x + 3', '=', '19'); None if there is no relation symbol."""
    parts = _RELRE.split(s, maxsplit=1)
    if len(parts) != 3:
        return None
    l, rel, r = (x.strip() for x in parts)
    return (l, rel, r) if l and r else None


def check(ex: Extraction) -> Extraction:
    """Fill status and rationale on every claim, in order. Returns the same object."""
    # id -> (lhs, rel, rhs) as the tutor (or the board) stated it
    stated: dict[str, tuple[sp.Expr, str, sp.Expr]] = {}
    for q in ex.board.quantities:
        try:
            rel = _split_relation(q.value)
            if rel:  # a board quantity may hold the problem's equation ("4*x + 3 = 19")
                stated[q.id] = (parse(rel[0]), rel[1], parse(rel[2]))
            else:
                stated[q.id] = (sp.Symbol(q.name), "=", parse(q.value))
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
                stated[c.id] = (parse(c.formal.lhs), c.formal.rel, parse(c.formal.rhs))
            except ParseError:
                pass
    return ex


def _share_token(a: str, b: str) -> bool:
    ta = {t for t in re.split(r"[_\W]+", a.lower()) if len(t) > 2}
    tb = {t for t in re.split(r"[_\W]+", b.lower()) if len(t) > 2}
    return bool(ta & tb)


def _constrainers(free: set, stated: dict, exclude: list[str]) -> list[str]:
    """Ids of stated equalities that mention one of `free` but are not in `exclude`."""
    out = []
    for k, (l, rel, r) in stated.items():
        if k in exclude or rel != "=":
            continue
        if free & (l.free_symbols | r.free_symbols):
            out.append(k)
    return out


def _check_one(c: Claim, stated: dict, status: dict) -> None:
    try:
        lhs, rhs = parse(c.formal.lhs), parse(c.formal.rhs)
    except ParseError as e:
        c.status = "unresolved"
        c.unresolved = Unresolved(reason="unparseable", missing=str(e))
        c.rationale = Rationale(pivot=str(e))
        return

    missing = [d for d in c.depends_on if d not in stated]
    if missing and (lhs.free_symbols or rhs.free_symbols):
        c.status = "unresolved"
        c.unresolved = Unresolved(reason="missing_referent", missing=f"depends on {missing} which has no value")
        c.rationale = Rationale(pivot=c.unresolved.missing)
        return

    # Substitute dependencies by their stated values. Only EQUALITIES carry a value: a symbol-valued
    # equality is an assignment; an expression-valued one replaces structurally matching sub-expressions
    # and is kept as an equation to solve against. Inequalities are dependencies for status only.
    lhs0, rhs0 = lhs, rhs
    orig_syms = lhs0.free_symbols | rhs0.free_symbols
    notes: list[str] = [f"ignored {missing}: no usable value, and the claim needs none"] if missing else []
    eqs = []
    unused_symbol_deps = []  # symbol-valued deps whose symbol never appears in the claim (extractor renamed it?)
    for d in c.depends_on:
        if d not in stated:
            continue
        dl, rel, dr = stated[d]
        if rel != "=":
            continue
        if dl.is_Symbol:
            if dl not in orig_syms and not dr.free_symbols:
                unused_symbol_deps.append((d, dl, dr))
            lhs, rhs = lhs.subs(dl, dr), rhs.subs(dl, dr)
        else:
            if not dl.is_Atom:
                lhs, rhs = lhs.subs(dl, dr), rhs.subs(dl, dr)
            eqs.append(sp.Eq(dl, dr))
    free = (lhs.free_symbols | rhs.free_symbols)
    if free and eqs:
        # First choice: solve the unknowns from the equations this claim depends on.
        try:
            sol = sp.solve(eqs, list(free), dict=True)
        except Exception:
            sol = []
        if len(sol) == 1:
            lhs, rhs = lhs.subs(sol[0]), rhs.subs(sol[0])
            free = lhs.free_symbols | rhs.free_symbols
    if free and c.kind != "given":
        # Second: a free symbol whose name is exactly a board quantity's (or earlier claim's) name takes
        # that value, even when the extractor forgot to list it in depends_on. Board entries come first
        # in `stated`, so they win over claims. Recorded in the rationale.
        for sym in sorted(free, key=str):
            for k, (dl, rel, dr) in stated.items():
                if rel == "=" and dl.is_Symbol and dl.name == sym.name and not dr.free_symbols and k not in c.depends_on:
                    lhs, rhs = lhs.subs(sym, dr), rhs.subs(sym, dr)
                    notes.append(f"{sym} taken from {k} by name")
                    break
        free = lhs.free_symbols | rhs.free_symbols
    if len(free) == 1 and len(unused_symbol_deps) == 1 and c.kind != "given":
        # Third: "eaten = 9" depending on q3 (eaten_cupcakes = 9): one unknown, one unused symbol
        # dependency, and the two names share a word. Read the unknown as that quantity under a shorter
        # name. Without the shared word this is a guess, and the claim stays unresolved.
        d, dl, dr = unused_symbol_deps[0]
        sym = next(iter(free))
        if _share_token(sym.name, dl.name):
            lhs, rhs = lhs.subs(sym, dr), rhs.subs(sym, dr)
            notes.append(f"{sym} read as {dl} ({d})")
            free = lhs.free_symbols | rhs.free_symbols
    if free and c.kind == "given":
        # A given that introduces variables ("2x + 3 = 13") is a constraint from the problem,
        # accepted as stated so later claims can be solved against it.
        c.status = "correct"
        c.rationale = Rationale(pivot=f"accepted as a constraint from the problem; introduces {sorted(map(str, free))}")
        return
    if free and c.formal.rel == "=" and c.kind in ("step", "conclusion"):
        # "6 + 8 - 9 = b": one side is a lone new symbol, the other a closed expression (judged BEFORE
        # substitution, so "area = 240 - 56" still counts after 240 - 56 became 184). That defines the
        # symbol; there is nothing to check, and later claims can be solved against it.
        if lhs0.is_Symbol and lhs0 in free:
            sym, expr, expr0 = lhs0, rhs, rhs0
        elif rhs0.is_Symbol and rhs0 in free:
            sym, expr, expr0 = rhs0, lhs, lhs0
        else:
            sym = expr = expr0 = None
        if sym is not None and not expr.free_symbols and not expr0.is_Atom \
                and not _constrainers({sym}, stated, c.depends_on):
            c.status = "correct"
            c.rationale = Rationale(computed=_fmt(sp.simplify(expr)), stated=str(sym),
                                    pivot=f"defines {sym} = {_fmt(sp.simplify(expr))}; nothing to check")
            return
    if free:
        c.status = "unresolved"
        others = _constrainers(free, stated, c.depends_on)
        if others:
            msg = f"{sorted(map(str, free))} is constrained by {others}, which this claim does not depend on"
        else:
            msg = f"unknown value for {sorted(map(str, free))}"
        c.unresolved = Unresolved(reason="missing_referent", missing=msg)
        c.rationale = Rationale(pivot=msg)
        return

    def _holds(a, b):
        if c.approximate and c.formal.rel == "=":
            tol = sp.Rational(5, 10 ** (_decimals(c.formal.rhs) + 1))
            return bool(abs(a - b) <= tol)
        return bool(_REL[c.formal.rel](a, b))

    L, R = sp.simplify(lhs), sp.simplify(rhs)
    holds = _holds(L, R)
    # If the claim spelled out every number itself, also evaluate it literally. "0.17*100 = 17" is true
    # even when an earlier step said 0.17*100 = 18; it contradicts that step rather than repeating it.
    literal = _holds(sp.simplify(lhs0), sp.simplify(rhs0)) if not orig_syms and (lhs0, rhs0) != (lhs, rhs) else None
    bad_dep = next((d for d in c.depends_on if status.get(d) in ("incorrect", "follows_from_error")), None)
    supplied = [d for d in c.depends_on if d in stated and stated[d][1] == "=" and not stated[d][0].is_Symbol]

    if holds and (bad_dep is None or literal is True):
        c.status = "correct"
        c.rationale = Rationale(pivot="; ".join(notes)) if notes else None
    elif holds:
        c.status = "follows_from_error"
        c.rationale = Rationale(computed=_fmt(L), stated=_fmt(R), because_of=bad_dep,
                                pivot=f"consistent with its inputs, but depends on {bad_dep} which is wrong")
    elif literal is True:
        c.status = "correct"
        c.rationale = Rationale(computed=_fmt(sp.simplify(lhs0)), stated=_fmt(sp.simplify(rhs0)),
                                because_of=supplied[0] if supplied else None,
                                pivot=f"true as written; contradicts {supplied} which stated a different value")
    else:
        c.status = "incorrect"
        if c.formal.rel == "=":
            pivot = f"{c.formal.lhs} evaluates to {_fmt(L)}, not {c.formal.rhs}"
        else:
            pivot = f"{c.formal.lhs} {c.formal.rel} {c.formal.rhs} is false ({_fmt(L)} vs {_fmt(R)})"
        if supplied and (lhs0, rhs0) != (lhs, rhs):
            pivot += f" (using the values stated in {supplied})"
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
