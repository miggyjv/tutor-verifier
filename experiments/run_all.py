"""Run the whole experiment suite in order, inside the budget, then write the reports.

    python -m experiments.run_all --plan          # the plan and the estimated cost; spends nothing
    python -m experiments.run_all                 # run it (resumable: rerun after any interruption)

Order
  1. dev      StepVerify calibrate and ProcessBench dev: the two v2 segmentations and the single 27B call, then the
              segmentation is chosen (`ablation select`), then every v2 config on dev
  2. test     StepVerify test, ProcessBench held-out, MR-GSM8K test: every config, old and new (cached turns are free)
  3. rewrites the rewrite study (injected fabrications; annotation rewrites when the labeled CSV is present)
  4. opus     the single Opus call, one set at a time, last, so the budget runs out on it and not on the rest
Each step checks the ledger first; the suite stops before a step that would cross TV_BUDGET_USD (default $20).
"""
from __future__ import annotations
import argparse, os

from experiments import ablation, rewrites
from experiments.common import Budget, load_split
from experiments.models import DEFAULTS

DEV = ablation.DEV_SPLITS
TEST = ("test", "pb_held", "mr_test")
NO_OPUS = [c for c in ablation.CONFIGS if c != "single_opus"]


def steps(a):
    out = []
    for split in DEV:
        n = len(load_split(split))
        out.append(("dev-segmentation", split, ["v2seg_fine", "v2seg_sentences", "single_27b"],
                    ablation.estimate(n, ["v2seg_fine", "v2seg_sentences", "single_27b"], a)))
    out.append(("select", "dev", None, 0.0))
    v2 = ablation.V2 + ablation.ENS + ["single_27b"]
    for split in DEV:
        out.append(("dev-v2", split, v2, ablation.estimate(len(load_split(split)), v2, a)))
    for split in TEST:
        out.append(("test", split, NO_OPUS, ablation.estimate(len(load_split(split)), ablation.V2 + ablation.ENS, a)))
    if not a.skip_rewrites:
        n = len(rewrites.injected_items("test"))
        out.append(("rewrites-injected", "test", None, n * 0.0002))      # cached from the first run: nearly free
        if rewrites.FIDELITY_CSV.exists():
            out.append(("rewrites-annotation", "test", None, 760 * 0.0005))
    if not a.skip_opus:
        for split in TEST:
            out.append(("opus", split, ["single_opus"], ablation.estimate(len(load_split(split)), ["single_opus"], a)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--opus-model", default=os.environ.get("TV_OPUS_MODEL", DEFAULTS["opus"]))
    ap.add_argument("--judge-model", default=DEFAULTS["judge"])
    ap.add_argument("--parser-model", default=DEFAULTS["parser"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--skip-rewrites", action="store_true")
    ap.add_argument("--skip-opus", action="store_true")
    a = ap.parse_args(argv)
    plan = steps(a)
    budget = Budget()
    print("\nPlan (upper-bound estimates; turns already run are free):")
    for what, split, _, cost in plan:
        print(f"  {what:20s} {split:10s} ${cost:6.2f}")
    print(f"  {'total':20s} {'':10s} ${sum(c for *_, c in plan):6.2f}   "
          f"(ledger: ${budget.spent:.2f} spent of ${budget.limit:.0f})")
    if a.plan:
        return
    common = ["--opus-model", a.opus_model, "--judge-model", a.judge_model, "--parser-model", a.parser_model,
              "--workers", str(a.workers)]
    for what, split, configs, cost in plan:
        budget = Budget()
        if budget.spent + cost > budget.limit:
            print(f"Stopping before {what} {split}: it would cross the ${budget.limit:.0f} budget "
                  f"(${budget.spent:.2f} spent). Raise TV_BUDGET_USD in .env and run again to continue.")
            break
        if what == "select":
            ablation.main(["select"])
        elif what.startswith("rewrites"):
            src = what.split("-")[1]
            rewrites.main(["run", "--source", src, "--split", split, "--judge-model", a.judge_model,
                           "--workers", str(a.workers), "--force"])
            rewrites.main(["score", "--source", src, "--split", split])
        else:
            ablation.main(["run", "--split", split, "--configs", ",".join(configs), "--force"] + common)
            ablation.main(["score", "--split", split])
    ablation.main(["report"])
    rewrites.main(["report"])
    print(f"\nLedger: ${Budget().spent:.2f}. Reports: experiments/results/ablation/summary.md, "
          "experiments/results/rewrites/summary.md")


if __name__ == "__main__":
    main()
