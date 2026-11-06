"""Run extraction + checking on N dev-slice cases and print the results for hand-checking.

  python scripts/run_dev.py --n 20            # needs ANTHROPIC_API_KEY (or .env)
  python scripts/run_dev.py --n 1 --dry-run   # print the prompt for the first case, no API call
"""
import argparse, json, random, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dotenv import load_dotenv
load_dotenv(ROOT / ".env")
from tutor_verifier.data import load_jsonl, build_cases, has_math
from tutor_verifier.extract import build_prompt, extract
from tutor_verifier.check import check, summarize

OUT = ROOT / "outputs" / "dev"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    split = json.loads((ROOT / "data/splits/moments_split.json").read_text())
    dev = set(split["dev"])
    moments = load_jsonl("moments")
    replays = [r for r in load_jsonl("benchmark_520") if r["prompt_mode"] == "plain"
               and "balanced_520:" + r["scenario_id"] in dev]
    cases = [c for c in build_cases(replays, moments) if has_math(c.burst.text)]
    random.Random(a.seed).shuffle(cases)
    cases = cases[:a.n]
    print(f"{len(cases)} dev cases selected from {len(replays)} plain dev replays")

    if a.dry_run:
        system, user = build_prompt(cases[0])
        print("=" * 100, "\nSYSTEM (first 1500 chars)\n", system[:1500], "\n", "=" * 100, "\nUSER\n", user)
        sys.exit(0)

    OUT.mkdir(parents=True, exist_ok=True)
    failed = []
    for c in cases:
        print("\n" + "=" * 100 + f"\n{c.case_id}  ({c.tutor_model})\nTUTOR: {c.burst.text}\n" + "-" * 100)
        try:
            ex = check(extract(c))
        except Exception as e:  # one bad extraction must not kill the run; record it and move on
            failed.append(c.case_id)
            (OUT / f"{c.case_id}.error.txt").write_text(f"{type(e).__name__}: {e}")
            print(f"EXTRACTION FAILED: {type(e).__name__}: {str(e)[:300]}")
            continue
        (OUT / f"{c.case_id}.json").write_text(ex.model_dump_json(indent=1))
        print(summarize(ex))
    print("\n" + "=" * 100 + f"\n{len(cases) - len(failed)}/{len(cases)} cases extracted; failed: {failed or 'none'}")
