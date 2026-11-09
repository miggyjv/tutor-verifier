"""Run the verifier (extract_solution + SymPy check) over generated solutions.

  .venv/bin/python scripts/verify_solutions.py [--limit N] [--ids a,b] [--workers 5]

Writes outputs/solutions/<solution_id>.json (full Extraction with statuses) and prints a summary.
"""
from __future__ import annotations
import argparse, json, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tutor_verifier.problems import load_problems  # noqa: E402
from tutor_verifier.extract import extract_solution  # noqa: E402
from tutor_verifier.check import check, summarize  # noqa: E402

load_dotenv(ROOT / ".env")
SOLS = ROOT / "data" / "solutions" / "solutions.jsonl"
OUT = ROOT / "outputs" / "solutions"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--ids", default=None)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    import anthropic
    client = anthropic.Anthropic()
    probs = {p.id: p for p in load_problems()}
    sols = [json.loads(l) for l in SOLS.open() if l.strip()]
    if a.ids:
        sols = [s for s in sols if s["solution_id"] in a.ids.split(",")]
    if a.limit:
        sols = sols[: a.limit]
    OUT.mkdir(parents=True, exist_ok=True)

    def run(s):
        ex = extract_solution(s["solution_id"], probs[s["problem_id"]].problem, s["text"], client)
        check(ex)
        (OUT / f"{s['solution_id']}.json").write_text(ex.model_dump_json(indent=1))
        return ex

    tot = {}
    with ThreadPoolExecutor(a.workers) as pool:
        futs = {pool.submit(run, s): s for s in sols}
        for fut in as_completed(futs):
            s = futs[fut]
            try:
                ex = fut.result()
            except Exception as e:
                import traceback
                print(f"FAIL {s['solution_id']}: {e}"); traceback.print_exc(); continue
            for c in ex.claims:
                tot[c.status] = tot.get(c.status, 0) + 1
            if not a.quiet:
                print(f"\n===== {s['solution_id']}  (answer_match={s['answer_match']})\n{summarize(ex)}")
    print("\nstatus totals:", dict(sorted(tot.items(), key=str)))


if __name__ == "__main__":
    main()
