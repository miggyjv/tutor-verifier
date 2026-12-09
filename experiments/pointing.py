"""How precisely each config points (free: reads the per-turn rows already on disk).

    python -m experiments.pointing [--splits test,pb_held,mr_test] [--configs single_27b,v2_quotes_llm,...]

For CORRECT actions on flawed solutions: the median length of the pointed span, and the share of pointed
characters that fall inside the labelled first wrong step. Also how often valid work was told it was wrong.
"""
from __future__ import annotations
import argparse, statistics as st

from experiments.common import JsonlCache, OUTPUTS

DEFAULT = "single_27b,single_opus,quotes_math,v2_quotes_llm,v2_quotes_math,v2_full,v2_full_ens"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", default="test,pb_held,mr_test")
    ap.add_argument("--configs", default=DEFAULT)
    a = ap.parse_args(argv)
    print(f"{'config':16s} {'corrections':>11s} {'median span':>11s} {'inside labelled step':>21s} {'valid told wrong':>17s}")
    for n in a.configs.split(","):
        inside = total = told = 0
        spans = []
        for s in a.splits.split(","):
            p = OUTPUTS / "ablation" / s / f"{n}.jsonl"
            if not p.exists():
                continue
            for r in JsonlCache(p).data.values():
                if r["action"] != "CORRECT" or not r["student_step"]:
                    continue
                a0, b0 = r["student_step"]
                if r["gold_first_error"] is None:
                    told += 1
                    continue
                ga, gb = r["gold_spans"][r["gold_first_error"]]
                inside += max(0, min(b0, gb) - max(a0, ga))
                total += b0 - a0
                spans.append(b0 - a0)
        if spans:
            print(f"{n:16s} {len(spans):11d} {st.median(spans):11.0f} {100 * inside / total:20.1f}% {told:17d}")


if __name__ == "__main__":
    main()
