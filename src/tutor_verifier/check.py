"""Stage 2 and 3: SymPy checker and deterministic rationale. No LLM anywhere in this file.

Semantics (docs/rubric.md section 2):
- A claim is evaluated with its dependencies substituted by their STATED values (what the tutor
  said), so a step that is consistent with an earlier slip is `follows_from_error`, not `incorrect`.
- `correct` requires the relation to hold AND every dependency to be correct.
"""
from __future__ import annotations
import random, re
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
            status[c.id] = "method"  # so a claim depending on it does not report a missing value
            continue
        if c.unresolved is not None or c.formal is None:
            c.status = "unresolved"
            if c.unresolved is None:
                c.unresolved = Unresolved(reason="unparseable", missing="no formal claim was produced")
            c.rationale = Rationale(pivot=f"unresolved ({c.unresolved.reason}): {c.unresolved.missing}")
            continue
        try:
            _check_one(c, stated, status, problem_ids={q.id for q in ex.board.quantities if q.source == "problem_text"})
        except Exception as e:  # SymPy can throw on exotic input; one bad claim must not sink the case
            c.status = "unresolved"
            c.unresolved = Unresolved(reason="unparseable", missing=f"checker error: {type(e).__name__}: {e}")
            c.rationale = Rationale(pivot=c.unresolved.missing)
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
    """Ids of stated equalities that constrain one of `free` and are not in `exclude`. "name = expr"
    constrains only `name` (it defines it; "length = 3*x + 10" says nothing about x); any other equation
    constrains every symbol it mentions."""
    out = []
    for k, (l, rel, r) in stated.items():
        if k in exclude or rel != "=":
            continue
        constrained = {l} if l.is_Symbol else (l.free_symbols | r.free_symbols)
        if free & constrained:
            out.append(k)
    return out


def _difference(a, b):
    """simplify(a - b) with unevaluated Derivative/Integral/Limit forms evaluated; None if SymPy fails."""
    try:
        return sp.simplify((a - b).doit())
    except Exception:
        return None


def _solve_unique(eqs: list, syms: set) -> Optional[dict]:
    """The single solution of `eqs` for every symbol in `syms` (or in the equations), else None."""
    # Drop identities (they constrain nothing); sp.Eq may already have collapsed one to True/False.
    if any(e is sp.false for e in eqs):
        return None
    eqs = [e for e in eqs if isinstance(e, sp.Equality) and _difference(e.lhs, e.rhs) != 0]
    if not eqs:
        return None
    allsyms = set(syms)
    for e in eqs:
        allsyms |= e.free_symbols
    try:
        sol = sp.solve(eqs, sorted(allsyms, key=str), dict=True)
    except Exception:
        return None
    return sol[0] if isinstance(sol, list) and len(sol) == 1 and isinstance(sol[0], dict) else None


def _samples(d, free: set, n: int = 6) -> Optional[list]:
    """|d| at n fixed pseudo-random points with every free symbol in (0.3, 2.5); None if evaluation fails."""
    rng = random.Random(224)
    out = []
    for _ in range(n):
        pt = {s: sp.Rational(rng.randint(3, 25), 10) for s in free}
        try:
            out.append(abs(complex(d.subs(pt).evalf(30))))
        except Exception:
            return None
    return out


def _identity_kind(lhs, rhs, free: set) -> tuple[Optional[str], object]:
    """How lhs = rhs behaves over the free symbols:
    "identity"  - the difference simplifies to 0 (proven);
    "numeric"   - it does not simplify, but vanishes at every sampled point (sqrt((a-b)**2) vs a-b);
    "constant"  - the difference is a nonzero constant (wrong for every value);
    None        - the difference depends on the symbols: an equation, not an identity."""
    d = _difference(lhs, rhs)
    if d is None:
        return None, None
    if d.has(sp.Order):
        # Taylor-series step: compare up to the stated order. "sin(x) = x - x**3/6 + O(x**5)" holds when
        # the series of the difference has no terms below x**5.
        try:
            d = sp.expand(d)
            o = d.getO()
            var = next(iter(o.free_symbols & free), None) if o is not None else None
            n = int(sp.degree(o.expr, var)) if var is not None else None
            rest = sp.simplify(sp.series(d.removeO(), var, 0, n).removeO()) if n is not None else None
        except Exception:
            rest = None
        if rest is None:
            return None, d
        if rest == 0:
            return "identity", sp.Integer(0)
        return "order", rest  # nonzero terms below the stated order: wrong
    if d == 0:
        return "identity", d
    if d.is_number:
        try:
            if abs(complex(d.evalf(30))) < 1e-12:
                return "identity", d
        except Exception:
            pass
        return "constant", d
    vals = _samples(d, free)
    if vals is not None and all(v < 1e-9 for v in vals):
        return "numeric", d
    return None, d


def _check_one(c: Claim, stated: dict, status: dict, problem_ids: set = frozenset()) -> None:
    try:
        lhs, rhs = parse(c.formal.lhs), parse(c.formal.rhs)
    except ParseError as e:
        c.status = "unresolved"
        c.unresolved = Unresolved(reason="unparseable", missing=str(e))
        c.rationale = Rationale(pivot=str(e))
        return

    missing = [d for d in c.depends_on if d not in stated and status.get(d) != "method"]

    # Substitute dependencies by their stated values. Only EQUALITIES carry a value: a symbol-valued
    # equality is an assignment (or a definition like "u = sqrt(x)"); an expression-valued one replaces
    # structurally matching sub-expressions and is kept as an equation to solve against. Inequalities
    # are dependencies for status only.
    lhs0, rhs0 = lhs, rhs
    orig_syms = lhs0.free_symbols | rhs0.free_symbols
    notes: list[str] = [f"ignored {missing}: no usable value, and the claim needs none"] if missing else []
    eqs = []
    unused_symbol_deps = []  # symbol-valued deps whose symbol never appears in the claim (extractor renamed it?)
    subs_pairs = []  # (pattern, replacement): symbol assignments and structural rewrites of sub-expressions
    for d in c.depends_on:
        if d not in stated:
            continue
        dl, rel, dr = stated[d]
        if rel != "=":
            continue
        if dl.is_Symbol:
            if dl not in orig_syms and not dr.free_symbols:
                unused_symbol_deps.append((d, dl, dr))
            if dl not in dr.free_symbols:
                subs_pairs.append((dl, dr))
        else:
            # Structural rewrite only for patterns that are a sum/product or mention a symbol. A bare
            # numeric power such as "sqrt(0)" makes SymPy's Pow substitution rewrite unrelated roots.
            if not dl.is_Atom and (dl.free_symbols or dl.is_Add or dl.is_Mul):
                subs_pairs.append((dl, dr))
            eqs.append(sp.Eq(dl, dr))
    # A substituted value may itself contain something another dependency rewrites ("V = pi*Integral(y**2,
    # ...)" and then "pi*Integral(y**2, ...) = pi*Integral((...)**4, ...)"), so apply all pairs until
    # nothing changes (bounded).
    for _ in range(4):
        before = (lhs, rhs)
        for dl, dr in subs_pairs:
            lhs, rhs = lhs.subs(dl, dr), rhs.subs(dl, dr)
        if (lhs, rhs) == before:
            break
    free = (lhs.free_symbols | rhs.free_symbols)
    if free and eqs:
        # First choice: solve the unknowns from the equations this claim depends on (for every symbol
        # those equations mention: "4f = 8" after two equations in f and g needs g solved too). A
        # parametric solution (x in terms of y) is used too; it turns a rearrangement into an identity.
        sol = _solve_unique(eqs, free)
        if sol:
            lhs, rhs = lhs.subs(sol), rhs.subs(sol)
            free = lhs.free_symbols | rhs.free_symbols

    identity = False

    def _try_identity() -> bool:
        """Identity check over the remaining free symbols. Returns True when the claim is settled as incorrect."""
        nonlocal identity
        if not free or identity or c.formal.rel != "=" or c.approximate:
            return False
        kind, d = _identity_kind(lhs, rhs, free)
        if kind == "identity":
            identity = True
            notes.append(f"holds for every value of {sorted(map(str, free))}")
        elif kind == "numeric":
            identity = True
            notes.append(f"holds at 6 sampled values of {sorted(map(str, free))}; not proven symbolically")
        elif kind in ("constant", "order"):
            supplied = [k for k in c.depends_on if k in stated and stated[k][1] == "="]
            if kind == "order":
                pivot = f"{c.formal.lhs} and {c.formal.rhs} differ by {_fmt(d)} below the stated order"
            else:
                pivot = f"{c.formal.lhs} and {c.formal.rhs} differ by {_fmt(d)} for every value of {sorted(map(str, free))}"
            if supplied and (lhs0, rhs0) != (lhs, rhs):
                pivot += f" (using the values stated in {supplied})"
            c.status = "incorrect"
            c.rationale = Rationale(computed=_fmt(sp.simplify(lhs)), stated=_fmt(sp.simplify(rhs)), pivot=pivot)
            return True
        return False

    # An algebraic step with a free variable ("(3x+10)+(x+12) = 4x+22") is checked as an identity:
    # the two sides are equal for every x, or differ by a constant (then it is simply wrong), or
    # differ by something that depends on x (then it is an equation, and needs a value below).
    if _try_identity():
        return
    if free and not identity and c.kind != "given":
        # Second: a free symbol whose name is exactly a board quantity's (or earlier claim's) name takes
        # that value, even when the extractor forgot to list it in depends_on. Board entries come first
        # in `stated`, so they win over claims. The value may itself have free symbols (a definition
        # like "V = pi*Integral(y**2, (x, 0, 6))"). Recorded in the rationale.
        bound: set = set()
        for _ in range(4):  # a bound value may introduce another bindable symbol
            progress = False
            for sym in sorted(free, key=str):
                if sym in bound:
                    continue
                for k, (dl, rel, dr) in stated.items():
                    if rel == "=" and dl.is_Symbol and dl.name == sym.name and k not in c.depends_on \
                            and sym not in dr.free_symbols:
                        lhs, rhs = lhs.subs(sym, dr), rhs.subs(sym, dr)
                        notes.append(f"{sym} taken from {k} by name")
                        bound.add(sym)
                        progress = True
                        break
            free = lhs.free_symbols | rhs.free_symbols
            if not progress or not free:
                break
        if _try_identity():
            return
    if len(free) == 1 and len(unused_symbol_deps) == 1 and c.kind != "given" and not identity:
        # Third: "eaten = 9" depending on q3 (eaten_cupcakes = 9): one unknown, one unused symbol
        # dependency, and the two names share a word. Read the unknown as that quantity under a shorter
        # name. Without the shared word this is a guess, and the claim stays unresolved.
        d, dl, dr = unused_symbol_deps[0]
        sym = next(iter(free))
        if _share_token(sym.name, dl.name):
            lhs, rhs = lhs.subs(sym, dr), rhs.subs(sym, dr)
            notes.append(f"{sym} read as {dl} ({d})")
            free = lhs.free_symbols | rhs.free_symbols
    if free and c.kind == "given" and not identity:
        # A given that introduces variables ("2x + 3 = 13") is a constraint from the problem,
        # accepted as stated so later claims can be solved against it.
        c.status = "correct"
        c.rationale = Rationale(pivot=f"accepted as a constraint from the problem; introduces {sorted(map(str, free))}")
        return
    if free and not identity and c.formal.rel == "=" and c.kind in ("step", "conclusion"):
        # "6 + 8 - 9 = b", "u = sqrt(x)": one side is a lone new symbol, the other a non-trivial expression
        # (judged BEFORE substitution, so "area = 240 - 56" still counts after 240 - 56 became 184). That
        # defines the symbol; there is nothing to check, and later claims can be solved against it.
        if lhs0.is_Symbol and lhs0 in free:
            sym, expr, expr0 = lhs0, rhs, rhs0
        elif rhs0.is_Symbol and rhs0 in free:
            sym, expr, expr0 = rhs0, lhs, lhs0
        else:
            sym = expr = expr0 = None
        if sym is not None and sym not in expr.free_symbols and not expr0.is_Atom \
                and not _constrainers({sym}, stated, c.depends_on):
            value = sp.simplify(expr)
            shown = _fmt(value) if not value.free_symbols else str(expr0)
            c.status = "correct"
            c.rationale = Rationale(computed=shown, stated=str(sym),
                                    pivot="; ".join([f"defines {sym} = {shown}; nothing to check"] + notes))
            return
    if free and not identity and c.kind == "step" and c.formal.rel == "=" and not missing \
            and not lhs0.is_Symbol and not rhs0.is_Symbol and not _constrainers(free, stated, []) \
            and all(d in problem_ids or status.get(d) == "method" for d in c.depends_on):
        # The equation a solution SETS UP from the problem ("2((3x+10)+(x+12)) = 76") introduces the
        # unknown; nothing stated so far constrains it, and the step cites only the problem. Whether it
        # models the problem correctly is not a SymPy question, so it is accepted as stated and said so.
        c.status = "correct"
        c.rationale = Rationale(pivot=f"set-up equation accepted as stated (not checked against the problem text); introduces {sorted(map(str, free))}")
        return
    if free and not identity and c.kind != "given":
        # Last: equations from the PROBLEM TEXT may be used without being cited; the problem is always a
        # legitimate input. Whiteboard descriptions and earlier claims are not, unless cited (see below).
        beqs = [sp.Eq(l, r) for k, (l, rel, r) in stated.items()
                if k in problem_ids and rel == "=" and k not in c.depends_on and not l.is_Symbol
                and free & (l.free_symbols | r.free_symbols)]
        sol = _solve_unique(eqs + beqs, free) if beqs else None
        if sol:
            lhs, rhs = lhs.subs(sol), rhs.subs(sol)
            free = lhs.free_symbols | rhs.free_symbols
            used = [k for k in stated if k in problem_ids and k not in c.depends_on]
            notes.append(f"{sorted(map(str, sol))} solved from the problem's {used}")
            if _try_identity():
                return
    if free and not identity:
        c.status = "unresolved"
        others = _constrainers(free, stated, c.depends_on)
        if missing:
            msg = f"depends on {missing} which has no value"
        elif others:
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
        if a.free_symbols or b.free_symbols:
            return _difference(a, b) == 0 if c.formal.rel == "=" else False
        return bool(_REL[c.formal.rel](a.doit(), b.doit()))

    L, R = sp.simplify(lhs.doit()), sp.simplify(rhs.doit())
    holds = True if identity else _holds(L, R)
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
