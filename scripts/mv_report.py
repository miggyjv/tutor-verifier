"""What the math verifier's answers are worth, from saved five-vote runs.

  .venv/bin/python scripts/mv_report.py calibrate
  .venv/bin/python scripts/mv_report.py test

Re-applies answer_key_judge.decide() to the saved votes, so the cutoffs in RULES can be changed and re-scored
without calling a model again. Ranges are 95% Wilson intervals.
"""
from __future__ import annotations
import json, math, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tutor_verifier import stepverify as S  # noqa: E402
from tutor_verifier.answer_key_judge import decide, RULES  # noqa: E402


def wilson(k: int, n: int) -> str:
    if n == 0:
        return "   -   (0 of 0)"
    z, p = 1.96, k / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return f"{p:5.1%}  ({k} of {n}; range {max(0, mid - half):.0%} to {min(1, mid + half):.0%})"


def report(split: str, rules: dict = RULES):
    items = {x["id"]: x for x in S.load_items(split)}
    n_wrong = sum(x["kind"] == "wrong" for x in items.values())
    n_correct = len(items) - n_wrong
    for path in sorted((ROOT / "outputs" / "math_verifier" / split).glob("*__v5.jsonl")):
        c = Counter()
        for line in path.read_text().splitlines():
            r = json.loads(line)
            it = items[r["id"]]
            gold = None if it["first_error"] is None else it["first_error"] + 1
            d = decide(r["votes"], r.get("number_check_step"), rules)
            v, step = d["verdict"], d["first_error_step"]
            tier = "confirmed" if d["step_confirmed"] else "unconfirmed"
            c[v] += 1
            c["cost"] += r["cost_usd"]
            if v == "NO_ERROR":
                c["no_error_right"] += gold is None
            elif v == "HAS_ERROR":
                c["has_error_right"] += gold is not None
                c[tier] += 1
                c[tier + "_exact"] += step == gold
                c[tier + "_near"] += gold is not None and step is not None and abs(step - gold) <= 1
                c[tier + "_on_correct"] += gold is None
            else:
                c["not_sure_wrong_sol"] += gold is not None
        n = len(items)
        print(f"\n=== {path.stem}  on {split}: {n_wrong} wrong + {n_correct} correct solutions, ${c['cost'] / n:.5f} each")
        print(f"answers given:  NO_ERROR {c['NO_ERROR'] / n:.0%}   HAS_ERROR {c['HAS_ERROR'] / n:.0%} "
              f"(step confirmed {c['confirmed'] / n:.0%}, not confirmed {c['unconfirmed'] / n:.0%})   NOT_SURE {c['NOT_SURE'] / n:.0%}")
        print("when it says NO_ERROR, the solution is correct:      ", wilson(c["no_error_right"], c["NO_ERROR"]))
        print("when it says HAS_ERROR, the solution is wrong:       ", wilson(c["has_error_right"], c["HAS_ERROR"]))
        print("  confirmed step is the labeled step:                ", wilson(c["confirmed_exact"], c["confirmed"]))
        print("  confirmed step is within one of it:                ", wilson(c["confirmed_near"], c["confirmed"]))
        print("  unconfirmed step is the labeled step:              ", wilson(c["unconfirmed_exact"], c["unconfirmed"]))
        print("  unconfirmed step is within one of it:              ", wilson(c["unconfirmed_near"], c["unconfirmed"]))
        print("wrong solutions caught (HAS_ERROR):                  ", wilson(c["has_error_right"], n_wrong))
        print("wrong solutions with a confirmed, exactly right step:", wilson(c["confirmed_exact"], n_wrong))
        print("correct solutions cleared (NO_ERROR):                ", wilson(c["no_error_right"], n_correct))
        fc = c["confirmed_on_correct"] + c["unconfirmed_on_correct"]
        print("correct solutions flagged HAS_ERROR (false alarm):   ", wilson(fc, n_correct))
        print("correct solutions with a CONFIRMED step (false correction):", wilson(c["confirmed_on_correct"], n_correct))
        print("wrong solutions passed as NO_ERROR (missed):         ", wilson(c["NO_ERROR"] - c["no_error_right"], n_wrong))


if __name__ == "__main__":
    report(sys.argv[1])
