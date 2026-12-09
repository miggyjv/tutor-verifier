"""Hard mode: the pipeline and the single calls on competition problems.

    python -m experiments.run_hard --plan       # what will run and its upper-bound cost; spends nothing
    python -m experiments.run_hard              # run it (resumable), then experiments/results/ablation/hard_summary.md

For each of ProcessBench MATH, OlympiadBench and Omni-MATH (300 turns each: 150 flawed, 150 correct, from the
test half of the problems): the single 27B call, the old deployed default, and the v2 configs, then Opus last.
Nothing is tuned here: the v2 segmentation and every rule come from the grade-school dev splits.
"""
from __future__ import annotations
import argparse, os

from experiments import ablation
from experiments.common import Budget, load_split
from experiments.models import DEFAULTS

SPLITS = ablation.HARD_SPLITS


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--opus-model", default=os.environ.get("TV_OPUS_MODEL", DEFAULTS["opus"]))
    ap.add_argument("--judge-model", default=DEFAULTS["judge"])
    ap.add_argument("--parser-model", default=DEFAULTS["parser"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--opus-workers", type=int, default=2)
    ap.add_argument("--skip-opus", action="store_true")
    a = ap.parse_args(argv)
    no_opus = [c for c in ablation.HARD_CONFIGS if c != "single_opus"]
    plan = []
    for split in SPLITS:
        a.split = split
        n = len(load_split(split))
        plan.append((split, no_opus, ablation.estimate(n, no_opus, a), n))
    if not a.skip_opus:
        for split in SPLITS:
            a.split = split
            n = len(load_split(split))
            plan.append((split, ["single_opus"], ablation.estimate(n, ["single_opus"], a), n))
    budget = Budget()
    print("\nHard-mode plan (upper-bound estimates; turns already run are free):")
    for split, cfgs, cost, n in plan:
        print(f"  {split:14s} {n:4d} turns  {'Opus' if cfgs == ['single_opus'] else 'pipeline + 27B':16s} ${cost:6.2f}")
    print(f"  total ${sum(c for _, _, c, _ in plan):.2f}   (ledger: ${budget.spent:.2f} spent of ${budget.limit:.0f})")
    if a.plan:
        return
    common = ["--opus-model", a.opus_model, "--judge-model", a.judge_model, "--parser-model", a.parser_model,
              "--workers", str(a.workers), "--opus-workers", str(a.opus_workers)]
    for split, cfgs, cost, _ in plan:
        budget = Budget()
        if budget.spent + cost > budget.limit:
            print(f"Stopping before {split} ({'Opus' if cfgs == ['single_opus'] else 'pipeline'}): it would cross the "
                  f"${budget.limit:.0f} budget (${budget.spent:.2f} spent). Raise TV_BUDGET_USD and run again.")
            break
        ablation.main(["run", "--split", split, "--configs", ",".join(cfgs), "--force"] + common)
        ablation.main(["score", "--split", split])
    ablation.main(["report"])
    print(f"\nLedger: ${Budget().spent:.2f}. Report: experiments/results/ablation/hard_summary.md")


if __name__ == "__main__":
    main()
