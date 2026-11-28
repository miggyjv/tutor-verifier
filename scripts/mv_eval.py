"""Run and score the math verifier on StepVerify.

  .venv/bin/python scripts/mv_eval.py baseline tune
  .venv/bin/python scripts/mv_eval.py run tune --model qwen/qwen3.5-9b --variant key [--votes 1] [--workers 8] [--limit N]
  .venv/bin/python scripts/mv_eval.py score tune            # every saved run on that split

Saved to outputs/math_verifier/<split>/<model>__<variant>__v<votes>.jsonl, one line per solution; re-running skips
solutions already saved. Scores: on wrong solutions, how often the exact first wrong step is named; on correct
solutions, how often no step is flagged; their harmonic mean (the ProcessBench "F1").
"""
from __future__ import annotations
import argparse, json, sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
load_dotenv(ROOT / ".env")
from tutor_verifier import stepverify as S  # noqa: E402
from tutor_verifier.answer_key_judge import verify, VARIANTS  # noqa: E402
from tutor_verifier.llm import slug  # noqa: E402

OUT = ROOT / "outputs" / "math_verifier"


def score(items: dict, preds: dict) -> dict:
    """preds: id -> 1-based step, None, or '?'. '?' counts as wrong on both kinds."""
    c = Counter()
    for i, p in preds.items():
        it = items[i]
        if it["kind"] == "wrong":
            gold = it["first_error"] + 1
            c["wrong"] += 1
            c["exact"] += p == gold
            c["near"] += isinstance(p, int) and abs(p - gold) <= 1
            c["detected"] += isinstance(p, int)
            c["early"] += isinstance(p, int) and p < gold
            c["late"] += isinstance(p, int) and p > gold
        else:
            c["correct"] += 1
            c["passed"] += p is None
        c["unreadable"] += p == "?"
    a = c["exact"] / max(c["wrong"], 1)
    b = c["passed"] / max(c["correct"], 1)
    return {"n_wrong": c["wrong"], "exact_step": a, "within_1": c["near"] / max(c["wrong"], 1),
            "detected": c["detected"] / max(c["wrong"], 1), "too_early": c["early"], "too_late": c["late"],
            "n_correct": c["correct"], "correct_passed": b, "f1": 2 * a * b / (a + b) if a + b else 0.0,
            "unreadable": c["unreadable"]}


def show(name: str, s: dict, cost: float | None = None):
    extra = f"  ${cost:.3f}" if cost is not None else ""
    print(f"{name:44s} exact {s['exact_step']:.3f}  ±1 {s['within_1']:.3f}  detected {s['detected']:.3f}  "
          f"(early {s['too_early']}, late {s['too_late']})  correct passed {s['correct_passed']:.3f}  "
          f"F1 {s['f1']:.3f}  n={s['n_wrong']}+{s['n_correct']}  unreadable {s['unreadable']}{extra}")


def baseline(split: str):
    items = {x["id"]: x for x in S.load_items(split)}
    preds = {}
    for i, it in items.items():
        flags = S.reference_flags(it)
        preds[i] = next((n for n, f in enumerate(flags, 1) if f), None)
    show("no model: number not in answer key", score(items, preds))
    show("no model: always 'no error'", score(items, {i: None for i in items}))


def run(split: str, model: str, variant: str, votes: int, workers: int, limit: int | None):
    items = S.load_items(split)[:limit]
    path = OUT / split / f"{slug(model)}__{variant}__v{votes}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if path.exists():  # keep only rows where every reading got a reply; failed API calls are run again
        kept = [l for l in path.read_text().splitlines() if "" not in json.loads(l)["replies"]]
        path.write_text("".join(l + "\n" for l in kept))
        done = {json.loads(l)["id"] for l in kept}
    todo = [x for x in items if x["id"] not in done]
    print(f"{path.name}: {len(done)} saved, {len(todo)} to run")
    spent, failed = 0.0, 0
    with ThreadPoolExecutor(max_workers=workers) as pool, path.open("a") as f:
        futs = {pool.submit(verify, x["problem"], x["reference"], x["steps"], model, variant, votes): x for x in todo}
        for n, fut in enumerate(as_completed(futs), 1):
            x, r = futs[fut], fut.result()
            spent += r["cost_usd"]
            f.write(json.dumps({"id": x["id"], **r}) + "\n"); f.flush()
            failed += bool(r["api_failures"])
            if n % 50 == 0:
                print(f"  {n}/{len(todo)}  ${spent:.3f}")
    print(f"done, ${spent:.3f} this run" + (f"; {failed} solutions still have a failed reading: run the same command again" if failed else ""))


def score_all(split: str):
    items = {x["id"]: x for x in S.load_items(split)}
    baseline(split)
    for path in sorted((OUT / split).glob("*.jsonl")):
        rows = [json.loads(l) for l in path.read_text().splitlines()]
        preds = {r["id"]: (r["first_error_step"] if r["verdict"] != "NOT_SURE" or r["votes"] != ["?"] else "?") for r in rows}
        for r in rows:  # a single unreadable vote is an unreadable answer
            if all(v == "?" for v in r["votes"]):
                preds[r["id"]] = "?"
        show(path.stem, score(items, preds), sum(r["cost_usd"] for r in rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["baseline", "run", "score"])
    ap.add_argument("split", choices=["tune", "calibrate", "test", "processbench", "sheet_variants"])
    ap.add_argument("--model", default="qwen/qwen3.5-9b")
    ap.add_argument("--variant", default="key", choices=VARIANTS)
    ap.add_argument("--votes", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    if a.cmd == "baseline":
        baseline(a.split)
    elif a.cmd == "run":
        run(a.split, a.model, a.variant, a.votes, a.workers, a.limit)
    else:
        score_all(a.split)
