"""How the math verifier's answers change with the extraction it is handed.

  .venv/bin/python scripts/mv_variants_report.py [--split test]

Same student responses, five extractions each (see mv_variants_build.py). "verbatim" is the reference point:
the student's own lines, untouched. --split test keeps only responses on the fidelity sheet's test problems.
"""
from __future__ import annotations
import argparse, json, sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tutor_verifier import stepverify as S  # noqa: E402
from tutor_verifier.answer_key_judge import decide  # noqa: E402


def pct(k, n):
    return f"{k:3d}/{n:<3d} {k / n:4.0%}" if n else "   -      "


def main(split: str | None):
    items = {x["id"]: x for x in S.load_items("sheet_variants") if split in (None, x["sheet_split"])}
    for path in sorted((ROOT / "outputs" / "math_verifier" / "sheet_variants").glob("*__v5.jsonl")):
        rows = {}
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r["id"] in items:
                rows[r["id"]] = decide(r["votes"], r.get("number_check_step"))
        c = defaultdict(Counter)
        for i, d in rows.items():
            it, k = items[i], c[(items[i]["kind"], items[i]["variant"])]
            step, flagged = d["first_error_step"], d["verdict"] == "HAS_ERROR"
            k["n"] += 1
            k["has_error"] += flagged
            k["no_error"] += d["verdict"] == "NO_ERROR"
            k["confirmed"] += d["step_confirmed"]
            k["blames_touched"] += flagged and it["touched_step"] is not None and it["variant"] != "omission" and step == it["touched_step"] and step not in it["gold_steps"]
            k["confirmed_blames_touched"] += d["step_confirmed"] and it["touched_step"] is not None and it["variant"] != "omission" and step == it["touched_step"] and step not in it["gold_steps"]
            if it["kind"] == "wrong":
                k["has_gold"] += bool(it["gold_steps"])
                k["exact"] += flagged and step in it["gold_steps"]
                k["confirmed_exact"] += d["step_confirmed"] and step in it["gold_steps"]
        print(f"\n=== {path.stem}" + (f"  (sheet split: {split})" if split else "  (all sheet splits)"))
        print("WRONG student solutions                 says error   names the student's   step confirmed   ...and it is the   names the step the")
        print("extraction         n   wrong step kept               wrong step                             student's step     EXTRACTION altered")
        for v in S.VARIANT_KINDS:
            k = c[("wrong", v)]
            if not k["n"]: continue
            print(f"{v:15s} {k['n']:4d}   {k['has_gold']:4d}            {pct(k['has_error'], k['n'])}   {pct(k['exact'], k['n'])}      "
                  f"{pct(k['confirmed'], k['n'])}   {pct(k['confirmed_exact'], k['confirmed'])}      {pct(k['blames_touched'], k['n'])}")
        print("CORRECT student solutions               cleared      says error            step confirmed   names the step the   ...with the step")
        print("extraction         n                                 (false alarm)         (false correction)  EXTRACTION altered   confirmed")
        for v in S.VARIANT_KINDS:
            k = c[("correct", v)]
            if not k["n"]: continue
            print(f"{v:15s} {k['n']:4d}                   {pct(k['no_error'], k['n'])}   {pct(k['has_error'], k['n'])}            "
                  f"{pct(k['confirmed'], k['n'])}      {pct(k['blames_touched'], k['n'])}           {pct(k['confirmed_blames_touched'], k['n'])}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "dev", "test"])
    main(ap.parse_args().split)
