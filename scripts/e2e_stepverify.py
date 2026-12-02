"""End-to-end run of the repo pipeline (controller.run_tutor) on StepVerify, scored like the course ablation.

Each solution's steps are joined into ONE paragraph, so the parser has to find the step boundaries itself
(on the dataset's own newline-split steps the verbatim fallback would just reproduce the gold steps).

  .venv/bin/python scripts/e2e_stepverify.py run   --split test [--limit N] [--workers 6]
  .venv/bin/python scripts/e2e_stepverify.py score --split test

run   appends one row per solution to outputs/e2e_stepverify/<name>.jsonl (gitignored; resumes where it stopped)
score writes results/e2e_stepverify/<name>/metrics.json and rows.csv (ids, actions, spans; no dataset text)

Localization is strict: a CORRECT counts only when at least half of the pointed-at student span lies inside
the gold first-error step. (With plain "any overlap", a one-step verbatim fallback covering the whole
paragraph would always count as a hit.)

Needs OPENROUTER_API_KEY in .env and data/raw/stepverify.json (see stepverify.py).
"""
from __future__ import annotations
import argparse, csv, json, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
load_dotenv(ROOT / ".env")
from tutor_verifier import stepverify as S  # noqa: E402
from tutor_verifier.answer_key_judge import verify  # noqa: E402
from tutor_verifier.controller import run_tutor  # noqa: E402
from tutor_verifier.extraction import hosted_extract  # noqa: E402


def make_extractor(model, allow_edits):
    def ext(problem, student):
        c = hosted_extract(model, problem, student, allow_edits=allow_edits)
        # WORKAROUND (see NOTES_FOR_AGENT.md, task 1): qwen3.5-9b usually returns bare strings instead of
        # {"source_quote": ...}. Treat each string as its exact quote; validate() still checks it.
        if isinstance(c, dict) and isinstance(c.get("steps"), list):
            c["steps"] = [{"source_quote": x} if isinstance(x, str) else x for x in c["steps"]]
        return c
    return ext


def one(it, args, ext, mv, fidelity):
    steps = [s.strip() for s in it["steps"]]
    student = " ".join(steps)
    spans, c = [], 0
    for s in steps:
        a = student.index(s, c)
        spans.append((a, a + len(s)))
        c = a + len(s)
    t = time.time()
    r = run_tutor(it["problem"], it["reference"], student, math_verify=mv, extractor=ext, fidelity=fidelity,
                  policy=args.policy)
    st = r.get("student_step")
    return dict(id=it["id"], gold_first_error=it["first_error"], gold_spans=spans,
                used_spans=[(x["start"], x["end"]) for x in r["steps"]],
                student_step=[st["start"], st["end"]] if st else None, action=r["action"],
                routes=[x.get("route") for x in r["trace"] if x.get("route")],
                fidelity=[x for x in r["trace"] if x.get("stage") == "fidelity"],
                parser_failed=any(x.get("reason") == "invalid_or_unavailable_extraction" for x in r["trace"]),
                math={k: v for k, v in (r.get("math") or {}).items() if k != "votes"},
                math_cost_usd=r["usage"]["reported_math_cost_usd"], latency_s=round(time.time() - t, 2))


def run(args, out):
    import os
    if not os.getenv("OPENROUTER_API_KEY"):
        sys.exit("OPENROUTER_API_KEY is not set (.env). Without it every row comes back UNRESOLVED.")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in open(out)} if out.exists() else set()
    items = [it for it in S.load_items(args.split) if it["id"] not in done][: args.limit]
    ext = make_extractor(args.parser_model, allow_edits=args.policy == "verified-edits")
    mv = partial(verify, model=args.math_model, variant="key", votes=5)
    fidelity = None
    if args.fidelity_bundle:
        from tutor_verifier.artifacts import FidelityBundle
        fidelity = FidelityBundle.load(args.fidelity_bundle, args.device)
    with open(out, "a") as f, ThreadPoolExecutor(args.workers) as pool:
        futs = [pool.submit(one, it, args, ext, mv, fidelity) for it in items]
        for k, fu in enumerate(as_completed(futs), 1):
            try:
                f.write(json.dumps(fu.result()) + "\n")
                f.flush()
            except Exception as e:  # keep going; rerun resumes the missing ids
                print("ERR", type(e).__name__, str(e)[:160], flush=True)
            if k % 25 == 0:
                print(k, "/", len(items), flush=True)


def strict_hit(r):
    if not r["student_step"] or r["gold_first_error"] is None:
        return False
    a, b = r["student_step"]
    ga, gb = r["gold_spans"][r["gold_first_error"]]
    ov = max(0, min(b, gb) - max(a, ga))
    return ov > 0 and ov / (b - a) >= 0.5


def score(args, out):
    rows = [json.loads(l) for l in open(out)]
    V = [r for r in rows if r["gold_first_error"] is None]
    W = [r for r in rows if r["gold_first_error"] is not None]
    c = lambda L, f: sum(1 for r in L if f(r))
    m = dict(split=args.split, policy=args.policy, parser_model=args.parser_model, math_model=args.math_model,
             n=len(rows), valid=len(V), wrong=len(W),
             parser_fallback=c(rows, lambda r: r["parser_failed"]),
             confirm_valid=c(V, lambda r: r["action"] == "CONFIRM"),
             false_correct_valid=c(V, lambda r: r["action"] == "CORRECT"),
             clarify_valid=c(V, lambda r: r["action"] == "CLARIFY"),
             unresolved=c(rows, lambda r: r["action"] == "UNRESOLVED"),
             false_confirm_wrong=c(W, lambda r: r["action"] == "CONFIRM"),
             correct_right_step=c(W, lambda r: r["action"] == "CORRECT" and strict_hit(r)),
             correct_wrong_step=c(W, lambda r: r["action"] == "CORRECT" and not strict_hit(r)),
             clarify_wrong=c(W, lambda r: r["action"] == "CLARIFY"),
             clarify_wrong_names_right_step=c(W, lambda r: r["action"] == "CLARIFY" and strict_hit(r)),
             always_confirm_correct_actions=len(V),
             mean_math_cost_usd=sum(r["math_cost_usd"] for r in rows) / len(rows),
             mean_latency_s=sum(r["latency_s"] for r in rows) / len(rows))
    m["correct_actions"] = m["confirm_valid"] + m["correct_right_step"]
    d = ROOT / "results" / "e2e_stepverify" / args.name
    d.mkdir(parents=True, exist_ok=True)
    (d / "metrics.json").write_text(json.dumps(m, indent=1) + "\n")
    with open(d / "rows.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "gold_first_error_0based", "action", "pointed_span", "strict_hit", "n_steps_used",
                    "parser_failed", "verdict", "first_error_step_1based", "step_confirmed"])
        for r in sorted(rows, key=lambda r: r["id"]):
            mm = r["math"] or {}
            w.writerow([r["id"], r["gold_first_error"], r["action"], r["student_step"], strict_hit(r),
                        len(r["used_spans"]), r["parser_failed"], mm.get("verdict"), mm.get("first_error_step"),
                        mm.get("step_confirmed")])
    print(json.dumps(m, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "score"))
    ap.add_argument("--split", default="test", choices=("tune", "calibrate", "test"))
    ap.add_argument("--policy", default="guarded", choices=("guarded", "verbatim", "verified-edits"))
    ap.add_argument("--parser-model", default="qwen/qwen3.5-9b")
    ap.add_argument("--math-model", default="qwen/qwen3.8-27b")
    ap.add_argument("--fidelity-bundle", type=Path)
    ap.add_argument("--device", choices=("cpu", "cuda"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--name", help="run name; default <policy>__<math model slug>")
    a = ap.parse_args()
    a.name = a.name or f"{a.policy}__{a.math_model.split('/')[-1]}"
    out = ROOT / "outputs" / "e2e_stepverify" / f"{a.name}.jsonl"
    run(a, out) if a.cmd == "run" else score(a, out)
