"""Inject every applicable error type into the saved dev extractions, re-run extract+check on the
modified tutor text, and report whether the verifier flagged the injected claim and nothing else.

  python scripts/inject_dev.py            # uses outputs/dev/*.json from run_dev.py, same case selection
  python scripts/inject_dev.py --workers 5 --types arith_result sign

Writes outputs/inject_dev/<case_id>__<error_type>.json and prints a per-type table.
"""
import argparse, json, random, sys, dataclasses
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dotenv import load_dotenv
load_dotenv(ROOT / ".env")
from tutor_verifier.data import load_jsonl, build_cases, has_math
from tutor_verifier.schema import Extraction
from tutor_verifier.extract import extract
from tutor_verifier.check import check, summarize
from tutor_verifier.inject import inject, ERROR_TYPES

DEV = ROOT / "outputs" / "dev"
OUT = ROOT / "outputs" / "inject_dev"


def select_cases(n, seed):
    split = json.loads((ROOT / "data/splits/moments_split.json").read_text())
    dev = set(split["dev"])
    moments = load_jsonl("moments")
    replays = [r for r in load_jsonl("benchmark_520") if r["prompt_mode"] == "plain"
               and "balanced_520:" + r["scenario_id"] in dev]
    cases = [c for c in build_cases(replays, moments) if has_math(c.burst.text)]
    random.Random(seed).shuffle(cases)
    return cases[:n]


def _overlaps(text, a, b):
    """Do substrings a and b overlap in text? (first occurrence each)"""
    if a not in text or b not in text:
        return False
    i, j = text.index(a), text.index(b)
    return i < j + len(b) and j < i + len(a)


def evaluate(case, rec):
    mod = dataclasses.replace(case, burst=dataclasses.replace(case.burst, text=rec.modified_text))
    ex = check(extract(mod))
    flagged = [c for c in ex.claims if c.status == "incorrect"]
    hits = [c for c in flagged if _overlaps(rec.modified_text, c.span, rec.modified_span)]
    extra = [c for c in flagged if c not in hits]
    downstream = [c for c in ex.claims if c.status == "follows_from_error"]
    return ex, {"hit": bool(hits), "hit_claims": [c.id for c in hits], "extra_incorrect": [c.id for c in extra],
                "follows_from_error": [c.id for c in downstream],
                "unresolved_on_injected_span": [c.id for c in ex.claims if c.status == "unresolved"
                                               and _overlaps(rec.modified_text, c.span, rec.modified_span)]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--inject-seed", type=int, default=224)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--types", nargs="*", default=ERROR_TYPES)
    a = ap.parse_args()

    cases = {c.case_id: c for c in select_cases(a.n, a.seed)}
    jobs = []
    for cid, case in cases.items():
        f = DEV / f"{cid}.json"
        if not f.exists():
            continue
        claims = Extraction.model_validate_json(f.read_text()).claims
        for et in a.types:
            rec = inject(case.burst.text, claims, et, random.Random(f"{a.inject_seed}:{cid}:{et}"), cid)
            if rec:
                jobs.append((case, rec))
    print(f"{len(jobs)} injections over {len(cases)} cases "
          f"({sum(1 for c in cases if (DEV / f'{c}.json').exists())} with saved extractions)")
    OUT.mkdir(parents=True, exist_ok=True)

    results = []
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        futs = {pool.submit(evaluate, case, rec): (case, rec) for case, rec in jobs}
        for fut in as_completed(futs):
            case, rec = futs[fut]
            try:
                ex, res = fut.result()
            except Exception as e:
                print(f"FAILED {rec.case_id} {rec.error_type}: {type(e).__name__}: {str(e)[:200]}")
                results.append({**rec.to_dict(), "error": str(e)})
                continue
            row = {**rec.to_dict(), **res}
            results.append(row)
            (OUT / f"{rec.case_id}__{rec.error_type}.json").write_text(json.dumps(
                {"record": rec.to_dict(), "result": res, "extraction": json.loads(ex.model_dump_json())}, indent=1))
            tag = "HIT " if res["hit"] else ("UNRES" if res["unresolved_on_injected_span"] else "MISS")
            print(f"\n{'=' * 100}\n[{tag}] {rec.case_id}  {rec.error_type}: {rec.correct_value!r} -> {rec.injected_value!r}"
                  f"\n  span: {rec.original_span!r}\n    ->  {rec.modified_span!r}"
                  + (f"\n  extra incorrect: {res['extra_incorrect']}" if res["extra_incorrect"] else ""))
            print(summarize(ex))

    (OUT / "summary.json").write_text(json.dumps(results, indent=1))
    print("\n" + "=" * 100)
    print(f"{'error_type':20s} {'tried':>5s} {'hit':>5s} {'unres':>5s} {'miss':>5s} {'extra_fp':>8s}")
    for et in a.types:
        rows = [r for r in results if r["error_type"] == et and "error" not in r]
        hit = sum(r["hit"] for r in rows)
        unres = sum(1 for r in rows if not r["hit"] and r["unresolved_on_injected_span"])
        extra = sum(1 for r in rows if r["extra_incorrect"])
        print(f"{et:20s} {len(rows):5d} {hit:5d} {unres:5d} {len(rows) - hit - unres:5d} {extra:8d}")
    ok = [r for r in results if "error" not in r]
    print(f"{'TOTAL':20s} {len(ok):5d} {sum(r['hit'] for r in ok):5d}")
