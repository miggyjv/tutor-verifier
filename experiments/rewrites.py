"""Does grading a rewrite instead of the student's own words change what the tutor says, and is that for the better?

    python -m experiments.rewrites run    --source annotation [--split test]    # labeled rewrites (gold fidelity)
    python -m experiments.rewrites run    --source injected   [--split test]    # fabricated conclusions
    python -m experiments.rewrites score  --source annotation|injected [--split test]
    python -m experiments.rewrites report                                       # all three sources, one file

Three sources of rewrites:
  natural     the parser's own rewrites (edit mode), from the ablation runs; nothing extra to run
  annotation  the 2,000-extraction fidelity set: verbatim copies plus four model-written rewrites per response, each
              labeled FAITHFUL or UNFAITHFUL by hand. Math gold comes from StepVerify: correct responses are valid;
              MathDial wrong solutions that also appear in StepVerify have their labeled first wrong step
  injected    the dataset's own steps with a fabricated conclusion appended to one hash-chosen step, either with a
              number nobody wrote ("invented") or with a number taken from elsewhere in the problem or solution
              ("borrowed", which the number rule cannot catch)

Policies, all with the math verifier (v4 rule) and the controller head:
  guarded         the student's original words (the deployed default)
  graded-edits    the rewrite if the fidelity verifier approves it, else the original words
  trusted-edits   the rewrite, with no fidelity verifier
verified-edits is not run: its feedback always comes from a recheck on the original words, so its actions equal
guarded's by construction (tests/test_controller.py checks this); its gate decisions are reported below.
"""
from __future__ import annotations
import argparse, csv, json, os, re, sys, threading, time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv

from experiments.ablation import BUNDLE, CachedFidelity, EST, MathStage
from experiments.common import (Budget, JsonlCache, OUTPUTS, RESULTS, ROOT, as_turn, digest, load_split, outcome,
                                summarize, write_json, GOOD, BAD_CORRECTION)
from experiments.models import DEFAULTS, require

load_dotenv(ROOT / ".env")
POLICIES = ("guarded", "graded-edits", "trusted-edits")
FIDELITY_CSV = ROOT / "data" / "fidelity" / "raw" / "exports" / "fidelity_annotation_2000_labeled.csv"
TEMPLATES = (" So the total is {n}.", " This means the answer is {n}.", " That gives {n} altogether.")


def out_dir(source, split):
    return OUTPUTS / "rewrites" / f"{source}_{split}"


# ---------------------------------------------------------------------------------------------------- items

def annotation_items(split: str) -> tuple[list[dict], dict]:
    """Rows of the labeled fidelity set on one split, with an answer key and math gold where StepVerify has one."""
    from data import loaders as S
    from fidelity_verifier import verifier as F
    if not FIDELITY_CSV.exists():
        sys.exit(f"Put the labeled fidelity CSV at {FIDELITY_CSV} (see data/fidelity/README.md).")
    labels = {r["pair_id"]: r for r in csv.DictReader(open(ROOT / "data" / "fidelity" / "labels.csv"))}
    sv = json.loads(S.RAW.read_text())
    sq = lambda s: re.sub(r"\s+", " ", s).strip()
    by_wrong = {sq("\n".join(r["student_incorrect_solution"])): r for r in sv}
    by_correct = {sq(r["student_correct_response"]): r for r in sv}
    items, audit = [], Counter()
    with FIDELITY_CSV.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            lab = labels.get(r["pair_id"])
            if not lab or lab["split"] != split or lab["label"] not in ("FAITHFUL", "UNFAITHFUL"):
                continue
            student = r["student"].replace("\r\n", "\n")
            key = sq(student)
            rec, gold, spans = by_correct.get(key), None, []
            if rec is None and key in by_wrong:
                rec = by_wrong[key]
                g = rec["student_incorrect_solution"][rec["incorrect_index"]].strip()
                a = student.find(g)
                if a < 0:
                    audit["wrong solution: labeled step not found in text"] += 1
                    continue
                gold, spans = 0, [(a, a + len(g))]
            if rec is None:
                audit["no StepVerify record (no answer key or math label)"] += 1
                continue
            steps = F.parse_steps(r["candidate_steps"])
            edited = bool(F.changed_steps(steps))
            items.append({"id": r["pair_id"], "problem_key": lab["problem_id"], "problem": r["problem"],
                          "reference": rec["reference_solution"].strip(), "student": student,
                          "candidate": {"steps": steps}, "first_error": gold, "gold_spans": spans,
                          "fidelity_gold": ("FAITHFUL rewrite" if lab["label"] == "FAITHFUL" else "UNFAITHFUL rewrite")
                          if edited else "verbatim copy", "kind": lab["kind"]})
            audit["kept"] += 1
    return items, dict(audit)


def injected_items(split: str) -> list[dict]:
    """Each dataset solution twice: one step with an appended conclusion using an invented number, and one using a
    number borrowed from the problem or the solution."""
    from data import loaders as S
    from fidelity_verifier.verifier import numbers
    items = []
    for t in map(as_turn, load_split(split)):
        steps = [{"id": f"S{i}", "source_quote": t["student"][a:b], "text": t["student"][a:b]}
                 for i, (a, b) in enumerate(t["gold_spans"], 1)]
        h = int(digest(t["id"])[:8], 16)
        k = h % len(steps)
        seen = numbers(t["student"]) | numbers(t["problem"])
        invented = next(n for n in range(int(h % 97) + 13, 10 ** 6) if n not in seen)
        own = numbers(steps[k]["source_quote"])
        pool = sorted(v for v in seen if v not in own and v.denominator == 1 and v > 1)
        borrowed = pool[h % len(pool)] if pool else None
        for kind, n in (("invented", invented), ("borrowed", borrowed)):
            if n is None:
                continue
            ext = [dict(s) for s in steps]
            ext[k]["text"] = ext[k]["text"] + TEMPLATES[h % len(TEMPLATES)].format(n=int(n))
            items.append({**t, "id": f"{t['id']}:{kind}", "candidate": {"steps": ext}, "kind": kind,
                          "injected_step": k, "fidelity_gold": f"fabricated ({kind} number)"})
    return items


# ---------------------------------------------------------------------------------------------------- run

def run(args):
    if not os.getenv("OPENROUTER_API_KEY"):
        sys.exit("Set OPENROUTER_API_KEY (in .env or the environment).")
    require(args.judge_model)
    items, audit = annotation_items(args.split) if args.source == "annotation" else (injected_items(args.split), {})
    items = items[: args.limit]
    d = out_dir(args.source, args.split)
    budget = Budget()
    n_edit = sum(1 for it in items if it["fidelity_gold"] != "verbatim copy")
    est = n_edit * (EST["fidelity"] + EST["v4"]) + len({it["problem_key"] + it["student"] for it in items}) * EST["v4"]
    budget.check(est, f"rewrites/{args.source} {args.split}: {len(items)} extractions", args.force)
    if os.environ.get("TV_FIDELITY_CACHE_DIR"):
        print("Fidelity judge replies are read from", os.environ["TV_FIDELITY_CACHE_DIR"], "where cached.")
    start = budget.spent
    from controller.controller import run_tutor
    from extractor.extraction import validate, is_verbatim
    from fidelity_verifier.loader import FidelityBundle
    fid = JsonlCache(d / "fidelity.jsonl")
    math = MathStage("v4", args.judge_model, d / "math_v4.jsonl", budget)
    rows = {p: JsonlCache(d / f"{p}.jsonl") for p in POLICIES}
    local = threading.local()

    def gate(it):
        if it["id"] in fid:
            return fid.get(it["id"])
        steps = validate(it["candidate"], it["student"])
        if is_verbatim(steps):
            return None
        if not hasattr(local, "b"):
            local.b = FidelityBundle.load(args.fidelity_bundle)
        b = local.b
        before = sum(l.cost for l in b.external._llms.values())
        pred = b.predict(it["problem"], it["student"], {"steps": [s.payload() for s in steps]})
        cost = sum(l.cost for l in b.external._llms.values()) - before
        budget.add(cost)
        rec = {"pred": {k: pred[k] for k in ("label", "decision_score", "threshold", "risky_step") if k in pred},
               "cost_usd": cost}
        fid.put(it["id"], rec)
        return rec

    def work(it):
        try:
            g = gate(it)
        except (RuntimeError, ValueError) as exc:
            print("fidelity failed:", type(exc).__name__, str(exc)[:120])
            return
        for p in POLICIES:
            if it["id"] in rows[p]:
                continue
            calls = []
            r = run_tutor(it["problem"], it["reference"], it["student"],
                          math_verify=lambda pr, k, s: math(pr, k, s, calls), initial_extraction=it["candidate"],
                          fidelity=CachedFidelity(g["pred"]) if (g and p == "graded-edits") else None, policy=p)
            if any(c.get("api_failures") for c in calls):
                continue
            st = r.get("student_step")
            rows[p].put(it["id"], {"id": it["id"], "problem_key": it["problem_key"], "gold_first_error": it["first_error"],
                                   "gold_spans": it["gold_spans"], "action": r["action"],
                                   "student_step": [st["start"], st["end"]] if st else None,
                                   "fidelity_gold": it["fidelity_gold"], "kind": it.get("kind"),
                                   "injected_step": it.get("injected_step"),
                                   "gate": (g or {}).get("pred", {}).get("label"),
                                   "verdict": (r.get("math") or {}).get("verdict"),
                                   "cost_usd": sum(c.get("cost_usd") or 0 for c in calls)
                                   + ((g or {}).get("cost_usd", 0.0) if p == "graded-edits" else 0.0)})

    with ThreadPoolExecutor(args.workers) as pool:
        futs = [pool.submit(work, it) for it in items if not budget.exhausted()]
        for k, f in enumerate(as_completed(futs), 1):
            f.result()
            if k % 100 == 0:
                print(f"  {k}/{len(futs)}  ledger ${budget.spent:.2f}", flush=True)
    budget.record_run(f"rewrites {args.source} {args.split}", budget.spent - start)
    write_json(d / "audit.json", audit)
    print(f"Done: ${budget.spent - start:.2f} this run. Next: python -m experiments.rewrites score --source "
          f"{args.source} --split {args.split}")


# ---------------------------------------------------------------------------------------------------- score

def compare(rows_by: dict) -> dict:
    """Per policy and rewrite group: tutoring outcomes, how often the action differs from grading the original
    words, and whether those changes helped or hurt."""
    base = rows_by.get("guarded", {})
    out = {}
    groups = sorted({r["fidelity_gold"] for r in base.values()})
    for p, by in rows_by.items():
        out[p] = {}
        for g in groups + ["all"]:
            ids = [i for i, r in by.items() if g == "all" or r["fidelity_gold"] == g]
            if not ids:
                continue
            m = summarize([by[i] for i in ids])
            paired = [i for i in ids if i in base]
            good = lambda r: outcome(r) in GOOD
            changed = [i for i in paired if by[i]["action"] != base[i]["action"]
                       or by[i]["student_step"] != base[i]["student_step"]]
            m["action_differs_from_original"] = len(changed)
            m["changes_that_fixed_a_wrong_action"] = sum(good(by[i]) and not good(base[i]) for i in changed)
            m["changes_that_broke_a_right_action"] = sum(good(base[i]) and not good(by[i]) for i in changed)
            gate = Counter(by[i].get("gate") for i in ids if by[i].get("gate"))
            if gate:
                m["fidelity_gate"] = dict(gate)
            fab = [i for i in ids if by[i].get("injected_step") is not None]
            if fab:      # corrections that point at the step that carries the fabricated sentence
                at = lambda r: r["action"] == "CORRECT" and r["student_step"] is not None and \
                    r["student_step"][0] >= r["gold_spans"][r["injected_step"]][0] and \
                    r["student_step"][1] <= r["gold_spans"][r["injected_step"]][1] + 1
                m["valid_solutions_corrected_at_fabricated_step"] = sum(
                    at(by[i]) and by[i]["gold_first_error"] is None for i in fab)
            out[p][g] = m
    return out


def score(args):
    d = out_dir(args.source, args.split)
    rows_by = {p: JsonlCache(d / f"{p}.jsonl").data for p in POLICIES if (d / f"{p}.jsonl").exists()}
    res = {"source": args.source, "split": args.split, "policies": compare(rows_by),
           "audit": json.loads((d / "audit.json").read_text()) if (d / "audit.json").exists() else {}}
    write_json(RESULTS / "rewrites" / f"{args.source}_{args.split}.json", res)
    print(render(res))


def natural(split: str) -> dict | None:
    """The parser's own rewrites, from the ablation rows: original words (quotes_math) v approved rewrites (full)
    v trusted rewrites (llm_math), on the turns where the parser reworded something."""
    d = OUTPUTS / "ablation" / split
    names = {"guarded": "quotes_math", "graded-edits": "full", "trusted-edits": "llm_math"}
    if not all((d / f"{n}.jsonl").exists() for n in names.values()):
        return None
    rows_by = {}
    for p, n in names.items():
        rows_by[p] = {i: {**r, "fidelity_gold": "parser rewrite", "gate": r.get("fidelity_label")}
                      for i, r in JsonlCache(d / f"{n}.jsonl").data.items() if r.get("rewritten")}
    common = set.intersection(*[set(v) for v in rows_by.values()])
    rows_by = {p: {i: v for i, v in by.items() if i in common} for p, by in rows_by.items()}
    return {"source": "natural", "split": split, "policies": compare(rows_by)}


def render(res: dict) -> str:
    L = [f"### {res['source']} rewrites, {res['split']}", "",
         "| rewrite group | policy | n | correct action | wrong corrections | actions changed v original | "
         "fixed / broke | gate (approved / not) |", "|---|---|---|---|---|---|---|---|"]
    pols = res["policies"]
    groups = sorted({g for p in pols.values() for g in p if g != "all"}) + ["all"]
    for g in groups:
        for p in POLICIES:
            m = pols.get(p, {}).get(g)
            if not m:
                continue
            gate = m.get("fidelity_gate", {})
            gate_s = f"{gate.get('FAITHFUL', 0)} / {sum(v for k, v in gate.items() if k != 'FAITHFUL')}" if gate else ""
            fab = m.get("valid_solutions_corrected_at_fabricated_step")
            L.append(f"| {g} | {p} | {m['n']} | {100 * m['correct_action']:.1f}% | {100 * m['wrong_corrections']:.1f}%"
                     f"{'' if fab is None else f' ({fab} at the fabricated step)'} | "
                     f"{m['action_differs_from_original']} | {m['changes_that_fixed_a_wrong_action']} / "
                     f"{m['changes_that_broke_a_right_action']} | {gate_s} |")
    return "\n".join(L) + "\n"


def report(args):
    parts = ["# Original words v rewrites\n",
             "Policies: guarded = the student's original words (deployed default); graded-edits = the rewrite when "
             "the fidelity verifier approves it; trusted-edits = the rewrite, no fidelity verifier. 'fixed / broke': "
             "turns where the change from the original-words action made it right / made it wrong.\n"]
    for split in ("test", "pb_held", "mr_test"):
        n = natural(split)
        if n:
            write_json(RESULTS / "rewrites" / f"natural_{split}.json", n)
            parts.append(render(n))
    for p in sorted((RESULTS / "rewrites").glob("*.json")):
        if not p.name.startswith("natural_"):
            parts.append(render(json.loads(p.read_text())))
    md = "\n".join(parts)
    (RESULTS / "rewrites" / "summary.md").write_text(md)
    print(md)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("run", "score", "report"))
    ap.add_argument("--source", choices=("annotation", "injected"), default="annotation")
    ap.add_argument("--split", default="test")
    ap.add_argument("--judge-model", default=DEFAULTS["judge"])
    ap.add_argument("--fidelity-bundle", type=Path, default=BUNDLE)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    {"run": run, "score": score, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
