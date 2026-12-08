"""End-to-end run of the repo pipeline (controller.run_tutor) on StepVerify or ProcessBench.

Each solution's steps are joined into ONE paragraph, so the parser has to find the step boundaries itself
(on the dataset's own newline-split steps the verbatim fallback would just reproduce the gold steps).

  .venv/bin/python scripts/e2e_stepverify.py run   --split test [--rule v3|v1] [--tag] [--limit N] [--workers 6]
  .venv/bin/python scripts/e2e_stepverify.py score --split test [--rule v3|v1] [--tag]

--split  tune | calibrate | test (StepVerify), or pb_dev | pb_held (ProcessBench GSM8K, halved by problem with a
         fixed seed; rules were developed on pb_dev, pb_held is the held-out half), or mr_test | mr_reserve
         (MR-GSM8K problems that are in neither of the other two; mr_test is about 400 turns picked by problem
         with a fixed seed, mr_reserve is the rest, kept unscored for a later version)
--rule   v3 (default): 3 readings, 2 more when they do not settle it. v4: v3 that starts with 1 reading and
         stops there when code agrees with it. v1: the poster rule, 5 readings.
--tag    v3 and v4: also run the model-backed code check that labels a correction "tested repair or slip"

run   appends one row per solution to outputs/e2e_stepverify/<name>.jsonl (gitignored; resumes where it stopped)
score writes results/e2e_stepverify/<name>/metrics.json and rows.csv (ids, actions, spans; no dataset text)

Localization is strict: a CORRECT counts only when at least half of the pointed-at student span lies inside
the gold first-error step. (With plain "any overlap", a one-step verbatim fallback covering the whole
paragraph would always count as a hit.)

Needs OPENROUTER_API_KEY in .env and data/raw/stepverify.json (see stepverify.py).
"""
from __future__ import annotations
import argparse, csv, json, random, sys, time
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
from tutor_verifier.v3 import verify_v3  # noqa: E402
from tutor_verifier.v4 import verify_v4  # noqa: E402

PB_SEED = 224
MR_TEST_TURNS = 400
GOOD, BAD_CORRECTION = ("confirm_valid", "correct_right_step"), ("correct_wrong_step", "false_correct_valid")


def load(split):
    if split in ("mr_test", "mr_reserve"):
        items = S.load_items("mr_gsm8k")
        keys = sorted({it["problem_key"] for it in items})
        random.Random(PB_SEED).shuffle(keys)
        size, test = {}, set()
        for it in items:
            size[it["problem_key"]] = size.get(it["problem_key"], 0) + 1
        for k in keys:                      # whole problems, until the test part has about MR_TEST_TURNS turns
            if sum(size[x] for x in test) >= MR_TEST_TURNS:
                break
            test.add(k)
        return [it for it in items if (it["problem_key"] in test) == (split == "mr_test")]
    if split not in ("pb_dev", "pb_held"):
        return S.load_items(split)
    items = S.load_items("processbench")
    keys = sorted({it["problem_key"] for it in items})
    random.Random(PB_SEED).shuffle(keys)
    dev = set(keys[: len(keys) // 2])
    return [it for it in items if (it["problem_key"] in dev) == (split == "pb_dev")]


def one(it, args, mv, fidelity):
    usage = {}
    ext = partial(hosted_extract, args.parser_model, allow_edits=args.policy == "verified-edits", usage=usage)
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
    return dict(id=it["id"], problem_key=it["problem_key"], gold_first_error=it["first_error"], gold_spans=spans,
                parser_cost_usd=usage.get("cost_usd", 0.0),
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
    items = [it for it in load(args.split) if it["id"] not in done][: args.limit]
    if args.rule in ("v3", "v4"):
        mv = partial(verify_v4 if args.rule == "v4" else verify_v3, model=args.math_model, variant="key", tag=args.tag)
    else:
        mv = partial(verify, model=args.math_model, variant="key", votes=5)
    fidelity = None
    if args.fidelity_bundle:
        from tutor_verifier.artifacts import FidelityBundle
        fidelity = FidelityBundle.load(args.fidelity_bundle, args.device)
    with open(out, "a") as f, ThreadPoolExecutor(args.workers) as pool:
        futs = [pool.submit(one, it, args, mv, fidelity) for it in items]
        for k, fu in enumerate(as_completed(futs), 1):
            try:
                f.write(json.dumps(fu.result()) + "\n")
                f.flush()
            except Exception as e:  # keep going; rerun resumes the missing ids
                print("ERR", type(e).__name__, str(e)[:160], flush=True)
            if k % 25 == 0:
                print(k, "/", len(items), flush=True)


def hit(span, r, gold):
    """Strict: at least half of the pointed-at span lies inside the gold step."""
    if not span or gold is None or gold >= len(r["gold_spans"]):
        return False
    a, b = span
    ga, gb = r["gold_spans"][gold]
    ov = max(0, min(b, gb) - max(a, ga))
    return ov > 0 and ov / (b - a) >= 0.5


def strict_hit(r):
    return hit(r["student_step"], r, r["gold_first_error"])


def outcome(r, golds=None):
    """golds: every step any teacher picked for this solution (StepVerify); default is the one labelled step."""
    wrong, a = r["gold_first_error"] is not None, r["action"]
    if a == "CONFIRM":
        return "false_confirm_wrong" if wrong else "confirm_valid"
    if a == "CORRECT":
        if not wrong:
            return "false_correct_valid"
        return "correct_right_step" if any(hit(r["student_step"], r, g) for g in (golds or [r["gold_first_error"]])) \
            else "correct_wrong_step"
    if a == "CLARIFY":
        return "clarify_wrong" if wrong else "clarify_valid"
    return "unresolved"


def teacher_sets():
    """StepVerify: the same wrong solution was often labelled by several teachers, who do not always pick the same
    first wrong step. {item id: every step any teacher picked for that exact solution}."""
    raw = json.loads(S.RAW.read_text())
    groups = {}
    for i, r in enumerate(raw):
        k = (S.norm(r["problem"]), tuple(S.norm(x) for x in r["student_incorrect_solution"]))
        groups.setdefault(k, []).append((i, r["incorrect_index"]))
    return {f"sv{i:04d}-wrong": sorted({g for _, g in m}) for m in groups.values() for i, _ in m}


def interval(labels, groups, wanted, B=2000, seed=0):
    """95% bootstrap interval for the share of turns whose label is in `wanted`, resampling whole problems."""
    by = {}
    for lab, g in zip(labels, groups):
        by.setdefault(g, []).append(lab in wanted)
    keys, rng, out = sorted(by), random.Random(seed), []
    for _ in range(B):
        pick = [by[rng.choice(keys)] for _ in keys]
        out.append(sum(map(sum, pick)) / sum(map(len, pick)))
    out.sort()
    return [round(out[int(.025 * B)], 4), round(out[int(.975 * B)], 4)]


def score(args, out):
    rows = [json.loads(l) for l in open(out)]
    n = len(rows)
    labs = [outcome(r) for r in rows]
    groups = [r.get("problem_key", r["id"]) for r in rows]
    c = lambda name: labs.count(name)
    V = [r for r in rows if r["gold_first_error"] is None]
    W = [r for r in rows if r["gold_first_error"] is not None]
    share = lambda L, wanted: round(sum(l in wanted for l in L) / n, 4)
    m = dict(split=args.split, policy=args.policy, rule=args.rule, code_tag=bool(args.tag),
             parser_model=args.parser_model, math_model=args.math_model, n=n, valid=len(V), wrong=len(W),
             parser_fallback=sum(r["parser_failed"] for r in rows),
             confirm_valid=c("confirm_valid"), false_correct_valid=c("false_correct_valid"),
             clarify_valid=c("clarify_valid"), unresolved=c("unresolved"),
             false_confirm_wrong=c("false_confirm_wrong"), correct_right_step=c("correct_right_step"),
             correct_wrong_step=c("correct_wrong_step"), clarify_wrong=c("clarify_wrong"),
             clarify_wrong_names_right_step=sum(l == "clarify_wrong" and strict_hit(r) for l, r in zip(labs, rows)),
             always_confirm_correct_actions=len(V))
    m["correct_actions"] = m["confirm_valid"] + m["correct_right_step"]
    m["rates"] = dict(correct_action=share(labs, GOOD), correct_action_ci95=interval(labs, groups, GOOD),
                      wrong_corrections=share(labs, BAD_CORRECTION),
                      wrong_corrections_ci95=interval(labs, groups, BAD_CORRECTION),
                      clarify=share(labs, ("clarify_valid", "clarify_wrong")),
                      missed_errors=share(labs, ("false_confirm_wrong",)), unresolved=share(labs, ("unresolved",)))
    if args.split in ("tune", "calibrate", "test"):
        ts = teacher_sets()
        any_t = [outcome(r, ts.get(r["id"])) for r in rows]
        m["rates_any_teacher"] = dict(correct_action=share(any_t, GOOD), wrong_corrections=share(any_t, BAD_CORRECTION))
    else:
        any_t = labs
    if args.rule in ("v3", "v4"):
        if args.rule == "v4":
            m["turns_by_readings"] = {str(k): sum((r["math"] or {}).get("readings") == k for r in rows) for k in (1, 3, 5)}
        m["extra_readings"] = sum(bool((r["math"] or {}).get("extra_readings")) for r in rows)
        tab = {}
        for r, lab, lab_any in zip(rows, labs, any_t):
            if r["action"] == "CORRECT":
                t = tab.setdefault(str((r["math"] or {}).get("backing")), dict(made=0, on_labelled_step=0, on_any_teacher_step=0))
                t["made"] += 1
                t["on_labelled_step"] += lab == "correct_right_step"
                t["on_any_teacher_step"] += lab_any == "correct_right_step"
        m["corrections_by_backing"] = tab
    m["mean_parser_cost_usd"] = sum(r.get("parser_cost_usd", 0) for r in rows) / n
    m["mean_math_cost_usd"] = sum(r["math_cost_usd"] for r in rows) / n
    m["mean_cost_usd"] = m["mean_parser_cost_usd"] + m["mean_math_cost_usd"]
    lat = sorted(r["latency_s"] for r in rows)
    m["mean_latency_s"], m["median_latency_s"], m["p90_latency_s"] = sum(lat) / n, lat[n // 2], lat[int(.9 * n)]
    d = ROOT / "results" / "e2e_stepverify" / args.name
    d.mkdir(parents=True, exist_ok=True)
    (d / "metrics.json").write_text(json.dumps(m, indent=1) + "\n")
    with open(d / "rows.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "gold_first_error_0based", "action", "pointed_span", "strict_hit", "n_steps_used",
                    "parser_failed", "verdict", "first_error_step_1based", "step_confirmed", "backing",
                    "extra_readings", "readings"])
        for r in sorted(rows, key=lambda r: r["id"]):
            mm = r["math"] or {}
            w.writerow([r["id"], r["gold_first_error"], r["action"], r["student_step"], strict_hit(r),
                        len(r["used_spans"]), r["parser_failed"], mm.get("verdict"), mm.get("first_error_step"),
                        mm.get("step_confirmed"), mm.get("backing"), mm.get("extra_readings"),
                        mm.get("readings")])
    print(json.dumps(m, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "score"))
    ap.add_argument("--split", default="test", choices=("tune", "calibrate", "test", "pb_dev", "pb_held", "mr_test", "mr_reserve"))
    ap.add_argument("--rule", default="v3", choices=("v3", "v4", "v1"))
    ap.add_argument("--tag", action="store_true", help="v3 and v4: run the model-backed code check for the backing label")
    ap.add_argument("--policy", default="guarded", choices=("guarded", "verbatim", "verified-edits"))
    ap.add_argument("--parser-model", default="qwen/qwen3.5-9b")
    ap.add_argument("--math-model", default="qwen/qwen3.8-27b")
    ap.add_argument("--fidelity-bundle", type=Path)
    ap.add_argument("--device", choices=("cpu", "cuda"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--name", help="run name; default <policy>__<math model slug>, plus __v3 / __v3tag (or __v4 / __v4tag) and, for "
                                   "splits other than test, __<split>")
    a = ap.parse_args()
    a.name = a.name or (f"{a.policy}__{a.math_model.split('/')[-1]}"
                        + ("" if a.rule == "v1" else f"__{a.rule}tag" if a.tag else f"__{a.rule}")
                        + ("" if a.split == "test" else f"__{a.split}"))
    out = ROOT / "outputs" / "e2e_stepverify" / f"{a.name}.jsonl"
    run(a, out) if a.cmd == "run" else score(a, out)
