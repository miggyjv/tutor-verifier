"""Check every live path with a few real calls before the full experiment suite spends money.

    python -m experiments.preflight            # about $0.05

  1. data      the downloaded files load, and the test sets have the sizes the project's results used
  2. models    every model id exists on OpenRouter (with prices), and the key works
  3. bundle    the shipped fidelity bundle loads (scikit-learn 1.6.1)
  4. smoke     two StepVerify test turns through the main configs (old and v2 segmentation, the 27B and Opus
               single calls), for real. Their rows are kept, so the
               full run reuses them instead of paying twice
Exits non-zero on any failure, so `make experiments` stops before the expensive part.
"""
from __future__ import annotations
import argparse, os, sys, traceback

from experiments.common import Budget, OUTPUTS, ROOT
from experiments.models import DEFAULTS, require

EXPECTED = {"test": 362, "pb_held": 180, "mr_test": 400}


def check(name, fn, failures):
    try:
        msg = fn()
        print(f"  ok    {name}: {msg}")
    except SystemExit as exc:
        failures.append(name)
        print(f"  FAIL  {name}: {exc}")
    except Exception as exc:
        failures.append(name)
        print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")
        traceback.print_exc(limit=2)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--opus-model", default=os.environ.get("TV_OPUS_MODEL", DEFAULTS["opus"]))
    ap.add_argument("--judge-model", default=DEFAULTS["judge"])
    ap.add_argument("--parser-model", default=DEFAULTS["parser"])
    ap.add_argument("--skip-smoke", action="store_true")
    a = ap.parse_args(argv)
    failures = []
    print("1. data")
    from experiments.common import load_split
    for split, n in EXPECTED.items():
        def f(split=split, n=n):
            got = len(load_split(split))
            if got != n:
                return f"{got} turns (the project's results used {n}: a different dataset revision or row order; " \
                       "results will not be comparable turn for turn)"
            return f"{got} turns"
        check(f"split {split}", f, failures)

    print("2. models")
    if not os.getenv("OPENROUTER_API_KEY"):
        failures.append("key")
        print("  FAIL  OPENROUTER_API_KEY is not set")
    for role, m in (("parser", a.parser_model), ("judge", a.judge_model), ("opus", a.opus_model)):
        def f(m=m):
            p = require(m)
            from math_verifier.llm import complete
            text, meta = complete(m, "Reply with the single word OK.", "Say OK.", max_tokens=5, temperature=0.0)
            Budget().add(meta.get("cost_usd") or 0.0)
            return (f"{m}: ${p['prompt'] * 1e6:.3f}/M in, ${p['completion'] * 1e6:.3f}/M out; "
                    f"replied {text.strip()[:20]!r}")
        check(role, f, failures)

    print("3. fidelity bundle")
    def f():
        import sklearn
        from fidelity_verifier.loader import FidelityBundle
        FidelityBundle.load(ROOT / "fidelity_verifier" / "bundle")
        return f"loaded with scikit-learn {sklearn.__version__}"
    check("bundle", f, failures)

    if not a.skip_smoke and not failures:
        print("4. smoke: 2 turns x 7 configs")
        def f():
            from experiments import ablation
            from experiments.common import JsonlCache
            smoke = ["llm_only", "full", "quotes_math", "single_27b", "single_opus", "v2seg_fine", "v2seg_sentences"]
            ablation.main(["run", "--split", "test", "--limit", "2", "--workers", "2", "--configs", ",".join(smoke),
                           "--opus-model", a.opus_model, "--judge-model", a.judge_model,
                           "--parser-model", a.parser_model, "--force"])
            d = OUTPUTS / "ablation" / "test"
            got = {n: len(JsonlCache(d / f"{n}.jsonl").data) for n in smoke if (d / f"{n}.jsonl").exists()}
            missing = [n for n in smoke if got.get(n, 0) < 2]
            if missing:
                raise RuntimeError(f"no rows for {missing}; see the messages above")
            r = next(iter(JsonlCache(d / "single_opus.jsonl").data.values()))
            return f"rows for every config; an Opus turn cost ${r['cost_usd']:.4f}"
        check("smoke", f, failures)

    print(f"\nLedger: ${Budget().spent:.3f}")
    if failures:
        sys.exit(f"Preflight failed: {', '.join(failures)}. Fix these before the full run.")
    print("Preflight passed.")


if __name__ == "__main__":
    main()
