"""Stage 1: claim extraction and board state (LLM). The only file that calls an LLM.

Context policy (plan section 4): scan the FULL context for the latest problem marker and recent
enrichment lines to build the board; show the last RECENT_TURNS lines verbatim for claims.
"""
from __future__ import annotations
import json, os, re
from pathlib import Path
from .data import Case, is_enrichment, is_problem_marker
from .schema import Extraction

MODEL = os.environ.get("TV_EXTRACT_MODEL", "claude-sonnet-5-5")
RECENT_TURNS = 30
ENRICH_WINDOW = 80
SCHEMA_DOC = (Path(__file__).resolve().parents[2] / "docs" / "claim-schema.md")

SYSTEM = """You are the extraction stage of a math-correctness verifier for tutoring transcripts.
You read a tutoring conversation and ONE tutor message, and you translate the tutor's mathematical
assertions into a fixed JSON schema. You do not judge whether the math is right. A separate solver does that.

Hard rules:
1. Never compute or correct. Record each claim exactly as the tutor stated it, even if obviously wrong.
   If the words form a definite statement ("one minus four"), record that statement; do not assume a
   transcription error and do not mark it ambiguous just because it is false.
2. Never invent a value the context does not contain. Mark the claim unresolved and name what is missing.
3. Every claim must quote an exact, contiguous substring of the tutor message as its span. No span, no claim.
4. Questions are not claims unless they presuppose a value. Praise is not a claim unless it endorses a value.
5. One relation per claim. Numbers in words become digits. Fractions stay fractions unless the tutor said a decimal.
6. Expressions must be parseable by SymPy: use * for multiplication, / for division, ** for powers, "mod" for remainders.
7. Method advice ("find a common denominator") is kind "method" with formal null.
8. The board lists the problem and every quantity the tutor could rely on, each tagged with its source and turn.
9. If a sentence has two readings that would be checked differently, mark it unresolved with reason
   "ambiguous_reading" and list both readings under hypotheses.
10. A board quantity may hold a whole equation as its value ("4*x + 3 = 19") when the problem is an
    equation. Claims that solve or restate it must list that quantity in depends_on.
11. When the tutor restates the problem's equation in the message ("For 4x + 3 = 19:"), emit it as a
    claim of kind "given" with the equation as its formal, depending on the board quantity it restates.
12. When the tutor endorses a multiple-choice letter ("Yes, C!"), formalize the VALUE that letter
    stands for, taken from the board or the problem text ("student_answer = 5", not "choice = C").
    If the options are not in the context, mark it unresolved with reason "missing_referent".
13. A conclusion that names a quantity ("the total area is 184") is formalized against the expression
    that produced it ("area = 240 - 56" depending on the step), not as a bare "A = 184". A bare
    "symbol = number" with nothing to solve against cannot be checked.

Output ONLY a JSON object matching the schema. No prose.

The schema document follows.
"""


def _render(items: list[dict]) -> str:
    return "\n".join(f"[{t['turn_number']}] {t['role'].upper()}: {t['text']}" for t in items)


def build_prompt(case: Case) -> tuple[str, str]:
    ctx = case.full_context()
    problem = next((t for t in reversed(ctx) if is_problem_marker(t["text"])), None)
    recent = ctx[-RECENT_TURNS:]
    recent_ids = {id(t) for t in recent}
    enrich = [t for t in ctx[-ENRICH_WINDOW:] if is_enrichment(t["text"]) and id(t) not in recent_ids]

    parts = []
    parts.append("## Problem marker (most recent PROBLEM_CHANGE in the full transcript)\n" +
                 (_render([problem]) if problem else "<none found>"))
    parts.append("## Earlier whiteboard descriptions (written by a vision model, source=enrichment)\n" +
                 (_render(enrich) if enrich else "<none>"))
    parts.append(f"## Last {len(recent)} transcript lines before the tutor message\n" + _render(recent))
    parts.append("## TUTOR MESSAGE TO EXTRACT FROM (turns " + ", ".join(map(str, case.burst.turn_numbers)) + ")\n" + case.burst.text)
    parts.append(f'Return the JSON object for case_id "{case.case_id}".')
    system = SYSTEM + "\n\n" + SCHEMA_DOC.read_text()
    return system, "\n\n".join(parts)


def _strip_fence(s: str) -> str:
    m = re.search(r"```(?:json)?\s*(.*?)```", s, re.S)
    return m.group(1) if m else s


# A backslash that starts no JSON escape is LaTeX the model forgot to double ("\\frac" written "\frac").
# "\b" and "\f" followed by a letter are LaTeX too (\boxed, \frac): backspace and form feed never occur here.
# "\n", "\t", "\r" before a letter stay ambiguous (\neq vs a newline) and are left alone.
# Both regexes consume an already-doubled "\\\\" as a unit so its second half is never treated as a lone escape.
_BAD_ESCAPE = re.compile(r'\\\\|\\(?!["\\/bfnrtu])')
_LATEX_BF = re.compile(r'\\\\|\\(?=[bf][a-zA-Z])')


def _double_lone(m: re.Match) -> str:
    return m.group() if m.group() == "\\\\" else "\\\\"


def _parse_json(text: str) -> dict:
    """json.loads, tolerating raw newlines inside strings and un-doubled LaTeX backslashes, and falling
    back to the first balanced {...} object in the text (models add trailing prose)."""
    text = _LATEX_BF.sub(_double_lone, _strip_fence(text))
    try:
        return json.loads(text, strict=False)
    except json.JSONDecodeError:
        pass
    text = _BAD_ESCAPE.sub(_double_lone, text)
    try:
        return json.loads(text, strict=False)
    except json.JSONDecodeError:
        start = text.find("{")
        if start < 0:
            raise
        obj, _ = json.JSONDecoder(strict=False).raw_decode(text[start:])
        return obj


def _dump_failure(text: str, err: Exception) -> None:
    d = Path(__file__).resolve().parents[2] / "outputs" / "extract_failures"
    d.mkdir(parents=True, exist_ok=True)
    import time
    (d / f"{int(time.time() * 1000)}.txt").write_text(f"# {err}\n\n{text}")


def extract(case: Case, client=None, retries: int = 1) -> Extraction:
    import anthropic
    client = client or anthropic.Anthropic()
    system, user = build_prompt(case)
    last_err = None
    for attempt in range(retries + 1):
        resp = client.messages.create(model=MODEL, max_tokens=16000, system=system,
                                      messages=[{"role": "user", "content": user}])
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        try:
            data = _parse_json(text)
            break
        except (json.JSONDecodeError, ValueError) as e:
            last_err = ValueError(f"{e} (stop_reason={resp.stop_reason}, {len(text)} chars)")
            _dump_failure(text, last_err)
    else:
        raise ValueError(f"extractor returned unparseable JSON after {retries + 1} attempts: {last_err}")
    data["case_id"] = case.case_id
    ex = Extraction.model_validate(data)
    # Enforce rule 3 mechanically: drop claims whose span is not in the burst.
    ex.claims = [c for c in ex.claims if c.span and c.span in case.burst.text]
    return ex


# ---------------------------------------------------------------------------------------------
# Student-solution mode (docs/dataset.md). Same schema, same checker; the input is a problem
# statement plus one written solution instead of a tutoring transcript.
# ---------------------------------------------------------------------------------------------

SOLUTION_SYSTEM = """You are the extraction stage of a math-correctness verifier for written student solutions.
You read ONE math problem and ONE student's written solution, and you translate the student's
mathematical assertions into a fixed JSON schema. You do not judge whether the math is right. A separate
solver does that.

Hard rules:
1. Never compute or correct. Record each claim exactly as the student wrote it, even if obviously wrong.
2. Never invent a value the problem or solution does not contain. Mark the claim unresolved and name what is missing.
3. Every claim must quote an exact, contiguous substring of the SOLUTION as its span (copy the LaTeX verbatim,
   including backslashes and braces). No span, no claim.
4. One relation per claim. A line like "$x = 3 = 1 + 2$" is two claims.
5. The input math is LaTeX. Formal expressions must be SymPy-parseable plain text: \\frac{a}{b} -> (a)/(b),
   \\cdot and \\times -> *, ^ -> **, \\sqrt{x} -> sqrt(x), \\pi -> pi, e^{x} -> exp(x), \\ln -> log,
   \\sin x -> sin(x), implicit products written out (2x -> 2*x), and derivative/integral results written as the
   resulting expression (a step "f'(x) = 2x" becomes lhs "Derivative(x**2, x)" rhs "2*x"; a definite integral
   step becomes lhs "Integral(2*x, (x, 0, 3))" rhs "9").
6. Method remarks ("use the chain rule") are kind "method" with formal null.
7. The board holds the problem text (source "problem_text") and every quantity or equation the problem gives,
   as quantities with source "problem_text". A quantity may hold a whole equation as its value.
8. Steps that use a value from the problem list that board quantity in depends_on; steps that use an earlier
   step's result list that step. A step that defines a new symbol from a closed expression ("let $u = x^2 + 1$")
   is a claim with that symbol as one side.
9. The final answer line is a claim of kind "conclusion", formalized against the expression that produced it.
10. If a sentence has two readings that would be checked differently, mark it unresolved with reason
    "ambiguous_reading" and list both readings under hypotheses.

Output ONLY a JSON object matching the schema. No prose.

The schema document follows.
"""


def build_solution_prompt(solution_id: str, problem: str, solution: str) -> tuple[str, str]:
    user = ("## PROBLEM\n" + problem + "\n\n## STUDENT SOLUTION TO EXTRACT FROM\n" + solution +
            f'\n\nReturn the JSON object for case_id "{solution_id}".')
    return SOLUTION_SYSTEM + "\n\n" + SCHEMA_DOC.read_text(), user


def extract_solution(solution_id: str, problem: str, solution: str, client=None, retries: int = 1) -> Extraction:
    import anthropic
    client = client or anthropic.Anthropic()
    system, user = build_solution_prompt(solution_id, problem, solution)
    last_err = None
    for attempt in range(retries + 1):
        resp = client.messages.create(model=MODEL, max_tokens=16000, system=system,
                                      messages=[{"role": "user", "content": user}])
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        try:
            data = _parse_json(text)
            break
        except (json.JSONDecodeError, ValueError) as e:
            last_err = ValueError(f"{e} (stop_reason={resp.stop_reason}, {len(text)} chars)")
            _dump_failure(text, last_err)
    else:
        raise ValueError(f"extractor returned unparseable JSON after {retries + 1} attempts: {last_err}")
    data["case_id"] = solution_id
    ex = Extraction.model_validate(data)
    ex.claims = [c for c in ex.claims if c.span and c.span in solution]
    return ex
