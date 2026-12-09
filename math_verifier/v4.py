"""v4 decision rule: v3, plus two changes that let code do more of the deciding.

    from math_verifier.v4 import verify_v4
    out = verify_v4(problem, answer_key, steps)       # same fields as verify_v3, plus:
    out["readings"]   how many readings were taken: 1, 3 or 5

Change 1, stop after ONE reading when code agrees with it
    the reading finds no wrong step AND the student's final number equals the key's   -> NO_ERROR
    the reading names step k, the number check names k, and the final numbers differ  -> HAS_ERROR, step k
                                                                                         (backing "number check")
  Otherwise take 2 more readings and go on exactly as v3 does.

Change 2, readings that name different sentences of the same stage count as agreeing
  The parser cuts a solution into sentences, so three readings that all found the same mistake can name three
  different sentences of it. stages() groups sentences by how the student laid the work out (a line ending in ":"
  belongs with the line after it; "First, ... Second, ..." markers start a stage). Then
    3 readings: at least 2 name step s and all 3 are in s's stage          -> HAS_ERROR, step s
    5 readings: at least 3 name step s and at least 4 are in s's stage     -> HAS_ERROR, step s
  Both get backing "same stage", which the tutor words softly. The tutor still points at one sentence: the most
  named one (the earliest on a tie).

Frozen on 2026-12-07 from StepVerify-calibrate and the development half of ProcessBench. On those two sets change 1
cut the cost per turn by about a third with the same accuracy, and change 2 moved a few ProcessBench turns from
Clarify to Correct (5 right, 2 wrong) and did nothing on StepVerify. See docs/math_verifier.md.
"""
from __future__ import annotations
import re, time
from collections import Counter
from .answer_key_judge import number_check_step
from .code_check import code_check
from .number_check import evidence_lines
from .answer_key_judge import quote_for
from .v3 import MODEL, _readings, _reason, answer_matches, first_pass, second_pass

MARK = re.compile(r"^\W*(?:step\s*\d+|first(?:ly)?|second(?:ly)?|third(?:ly)?|fourth|fifth|sixth|seventh|eighth|ninth|"
                  r"tenth|next|then|finally|lastly|\(?\d{1,2}[.)])(?=\W|$)", re.I)


def stages(steps: list[str]) -> list[int]:
    """Stage number (0-based, never going down) for each step.
    A step that ends with ':' introduces the next one, so the two share a stage. When at least two steps open with
    a stage marker ("First", "Next", "Step 2", "3."), a stage runs from one marker to the next."""
    n = len(steps)
    new = [True] * n
    marked = [bool(MARK.match(s)) for s in steps]
    if sum(marked) >= 2:
        first = marked.index(True)
        new = [i <= first or marked[i] for i in range(n)]
    for i in range(1, n):
        if steps[i - 1].rstrip().endswith(":"):
            new[i] = False
    out, cur = [], -1
    for i in range(n):
        cur += new[i] or i == 0
        out.append(cur)
    return out


def same_stage_step(votes, stage, need_step: int, need_stage: int):
    """The step named at least need_step times whose stage holds at least need_stage of the readings, else None."""
    said = [v for v in votes if isinstance(v, int) and 1 <= v <= len(stage)]
    for s, count in sorted(Counter(said).items(), key=lambda kv: (-kv[1], kv[0])):
        if count >= need_step and sum(stage[v - 1] == stage[s - 1] for v in said) >= need_stage:
            return s
    return None


def one_reading(vote, check, answer_matches_key: bool, n_steps: int):
    """Decide from a single reading when code agrees with it, else None."""
    if vote is None and answer_matches_key:
        return {"verdict": "NO_ERROR", "first_error_step": None, "step_confirmed": False, "confidence": 1.0}
    if isinstance(vote, int) and 1 <= vote <= n_steps and check == vote and not answer_matches_key:
        return {"verdict": "HAS_ERROR", "first_error_step": vote, "step_confirmed": True, "confidence": 1.0}
    return None


def _same_stage(step, votes):
    return {"verdict": "HAS_ERROR", "first_error_step": step, "step_confirmed": True,
            "confidence": sum(v == step for v in votes) / len(votes)}


def verify_v4(problem: str, answer_key: str, steps: list[str], model: str = MODEL, variant: str = "key",
              tag: bool = False) -> dict:
    """tag=True also runs the model-backed code check on corrections the number check does not back (as in v3)."""
    start = time.monotonic()
    check = number_check_step(problem, answer_key, steps)
    matches = answer_matches(steps, answer_key)
    stage = stages(steps)
    runs = _readings(1, problem, answer_key, steps, model, variant)
    out = one_reading(runs[0][0], check, matches, len(steps))
    by_stage = False
    if out is None:
        runs += _readings(2, problem, answer_key, steps, model, variant)
        votes = [r[0] for r in runs]
        out = first_pass(votes, matches)
        if out is None:
            s = same_stage_step(votes, stage, 2, 3)
            if s:
                out, by_stage = _same_stage(s, votes), True
    if out is None:
        runs += _readings(2, problem, answer_key, steps, model, variant)
        votes = [r[0] for r in runs]
        out = second_pass(votes)
        if out["verdict"] == "NOT_SURE":
            s = same_stage_step(votes, stage, 3, 4)
            if s:
                out, by_stage = _same_stage(s, votes), True
    votes, replies = [r[0] for r in runs], [r[2] for r in runs]
    cost = sum((r[1].get("cost_usd") or 0) for r in runs)
    backing, cc = None, None
    if out["step_confirmed"]:
        top = out["first_error_step"]
        if by_stage:
            backing = "same stage"
        elif len(runs) == 5:
            backing = "4 of 5 readings"
        elif check == top:
            backing = "number check"
        else:
            backing = "model only"
            if tag:
                cc = code_check(problem, answer_key, steps, top, _reason(replies, top))
                cost += cc["cost_usd"]
                if cc["backed"]:
                    backing = "tested repair or slip"
    out.update(votes=votes, number_check_step=check, backing=backing, readings=len(runs),
               extra_readings=len(runs) == 5, code_check=cc, model=model, variant=variant, cost_usd=cost,
               evidence=evidence_lines({"problem": problem, "reference": answer_key, "steps": steps}),
               latency_s=time.monotonic() - start,
               quote=quote_for(replies, votes, out.get("first_error_step")) if out["verdict"] != "NO_ERROR" else None,
               replies=replies, rambled=[bool(r[1].get("rambled")) for r in runs],
               api_failures=[r[1].get("error") for r in runs if r[2] == ""])
    return out
