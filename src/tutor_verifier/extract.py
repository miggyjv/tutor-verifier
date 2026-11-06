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
2. Never invent a value the context does not contain. Mark the claim unresolved and name what is missing.
3. Every claim must quote an exact, contiguous substring of the tutor message as its span. No span, no claim.
4. Questions are not claims unless they presuppose a value. Praise is not a claim unless it endorses a value.
5. One relation per claim. Numbers in words become digits. Fractions stay fractions unless the tutor said a decimal.
6. Expressions must be parseable by SymPy: use * for multiplication, / for division, ** for powers, "mod" for remainders.
7. Method advice ("find a common denominator") is kind "method" with formal null.
8. The board lists the problem and every quantity the tutor could rely on, each tagged with its source and turn.
9. If a sentence has two readings that would be checked differently, mark it unresolved with reason
   "ambiguous_reading" and list both readings under hypotheses.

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


def extract(case: Case, client=None) -> Extraction:
    import anthropic
    client = client or anthropic.Anthropic()
    system, user = build_prompt(case)
    resp = client.messages.create(model=MODEL, max_tokens=4000, temperature=0, system=system,
                                  messages=[{"role": "user", "content": user}])
    text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
    data = json.loads(_strip_fence(text))
    data["case_id"] = case.case_id
    ex = Extraction.model_validate(data)
    # Enforce rule 3 mechanically: drop claims whose span is not in the burst.
    ex.claims = [c for c in ex.claims if c.span and c.span in case.burst.text]
    return ex
