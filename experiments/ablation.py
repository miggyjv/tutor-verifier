"""Ablations: the pipeline with each part removed, every combination, and an Opus-class single call, with cost.

    python -m experiments.ablation run    --split test [--configs all] [--limit N] [--workers 6]
    python -m experiments.ablation score  --split test
    python -m experiments.ablation select                      # v2: pick the segmentation on the dev splits
    python -m experiments.ablation report                      # one table over every scored split

Every configuration ends in the same controller head, which maps the evidence to CONFIRM / CORRECT / CLARIFY and
always points at the student's own quoted span. The "LLM" is the base system without the two verifiers: the 9B
parser (edit mode, so it may reword steps) and one 27B reading of the steps against the answer key.

  config            extraction / what gets graded                       math stage
  llm_only          the parser's steps as written (rewrites trusted)    one 27B reading
  llm_fidelity      rewrites only if the fidelity verifier approves     one 27B reading
  llm_math          the parser's steps as written (rewrites trusted)    math verifier (v4 rule)
  full              rewrites only if the fidelity verifier approves     math verifier (v4 rule)
  quotes_llm        the student's quoted spans only (deployed default)  one 27B reading
  quotes_math       the student's quoted spans only (deployed default)  math verifier (v4 rule)
  single_27b        one 27B call on the raw text picks the action       -
  single_opus       one Opus-class call on the raw text picks the action -

Version 2 (v2_*), built after the first run showed the pipeline lost mainly on pointing, not on judgment: its
9B parser merged steps, so a correction covered too much text to count as the labelled step.
  pointing     the judge also names the wrong words in the step it flags ("key+quote" prompt), and the controller
               narrows the correction to them; steps are finer: a "fine" 9B prompt (one sentence or calculation
               per step) or plain sentence splitting, whichever wins on the dev splits (`select`)
  rewrites     a 27B rewriter makes stated calculations explicit and resolves references, nothing else; the
               fidelity verifier decides which rewrites may be graded
  ensemble     *_ens: the config's turn and a single raw-text 27B call; if they disagree, a third raw-text reading
               (temperature 0.7) decides; with no majority the tutor asks

  config               steps graded                                     math stage
  v2seg_fine           quotes, fine 9B segmentation                     one 27B reading, names the wrong words
  v2seg_sentences      quotes, sentence segmentation                    one 27B reading, names the wrong words
  v2_quotes_llm        quotes (segmentation chosen on dev)              one 27B reading, names the wrong words
  v2_quotes_math       quotes                                           math verifier (v4), names the wrong words
  v2_llm_only          27B rewrites, trusted                            one 27B reading
  v2_llm_fidelity      27B rewrites the fidelity verifier approves      one 27B reading
  v2_llm_math          27B rewrites, trusted                            math verifier (v4)
  v2_full              27B rewrites the fidelity verifier approves      math verifier (v4)
  v2_*_ens             the config above + the raw-text call + a tie-breaker

All pipeline configs share one parser call per turn and one fidelity verdict per turn, and identical step lists
share one math result, so differences between configs come from the configs, not from sampling. The cost of a
config is what it would cost on its own: the shared calls are charged to every config that uses them.
"""
from __future__ import annotations
import argparse, csv, json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv

from experiments.common import (Budget, JsonlCache, OUTPUTS, RESULTS, ROOT, as_turn, digest, load_split, mcnemar,
                                outcome, summarize, teacher_sets, write_json, GOOD)
from experiments.models import DEFAULTS, call_cost, require

load_dotenv(ROOT / ".env")

CONFIGS = {
    "llm_only": dict(label="LLM only", policy="trusted-edits", math="single"),
    "llm_fidelity": dict(label="LLM + fidelity verifier", policy="graded-edits", math="single"),
    "llm_math": dict(label="LLM + math verifier", policy="trusted-edits", math="v4"),
    "full": dict(label="Full pipeline", policy="graded-edits", math="v4"),
    "quotes_llm": dict(label="LLM, quoted spans only", policy="guarded", math="single"),
    "quotes_math": dict(label="Math verifier, quoted spans only (deployed default)", policy="guarded", math="v4"),
    "single_27b": dict(label="One 27B call, raw text", single="judge"),
    "single_opus": dict(label="One Opus call, raw text", single="opus"),
    # version 2
    "v2seg_fine": dict(label="v2 segmentation: fine 9B steps (LLM, quotes)", v2=True, seg="fine", source="quotes",
                       policy="guarded", math="single"),
    "v2seg_sentences": dict(label="v2 segmentation: sentences (LLM, quotes)", v2=True, seg="sentences",
                            source="quotes", policy="guarded", math="single"),
    "v2_quotes_llm": dict(label="v2 LLM, quoted spans only", v2=True, seg="auto", source="quotes", policy="guarded",
                          math="single"),
    "v2_quotes_math": dict(label="v2 math verifier, quoted spans only", v2=True, seg="auto", source="quotes",
                           policy="guarded", math="v4"),
    "v2_llm_only": dict(label="v2 LLM only (27B rewrites trusted)", v2=True, seg="auto", source="rewrite",
                        policy="trusted-edits", math="single"),
    "v2_llm_fidelity": dict(label="v2 LLM + fidelity verifier", v2=True, seg="auto", source="rewrite",
                            policy="graded-edits", math="single"),
    "v2_llm_math": dict(label="v2 LLM + math verifier", v2=True, seg="auto", source="rewrite",
                        policy="trusted-edits", math="v4"),
    "v2_full": dict(label="v2 full pipeline", v2=True, seg="auto", source="rewrite", policy="graded-edits",
                    math="v4"),
    "v2_quotes_llm_ens": dict(label="v2 LLM, quoted spans + ensemble", ensemble_of="v2_quotes_llm"),
    "v2_llm_fidelity_ens": dict(label="v2 LLM + fidelity verifier + ensemble", ensemble_of="v2_llm_fidelity"),
    "v2_full_ens": dict(label="v2 full pipeline + ensemble", ensemble_of="v2_full"),
}
HARD_SPLITS = ("hard_math", "hard_olympiad", "hard_omni")
HARD_ENV = {"TV_ANSWER_MATCH": "symbolic", "TV_NUMBER_CHECK": "off", "TV_MAX_STEPS": "80",
            "TV_PARSER_MAX_TOKENS": "8000"}
HARD_FACTOR = 4          # competition solutions are about four times longer: per-turn cost estimate x4
HARD_CONFIGS = ["single_27b", "single_opus", "quotes_math", "v2_quotes_llm", "v2_quotes_math", "v2_llm_fidelity",
                "v2_full", "v2_quotes_llm_ens", "v2_full_ens"]


def apply_hard(split: str):
    """Hard splits: symbolic final-answer matching, no number check, longer solutions allowed."""
    if split.startswith("hard_"):
        os.environ.update(HARD_ENV)


V1 = [n for n, c in CONFIGS.items() if not c.get("v2") and "ensemble_of" not in c and "single" not in c]
V2 = [n for n, c in CONFIGS.items() if c.get("v2")]
ENS = [n for n, c in CONFIGS.items() if "ensemble_of" in c]
SELECTION = OUTPUTS / "ablation" / "selection.json"
DEV_SPLITS = ("calibrate", "pb_dev")
# rough per-call costs from earlier runs, used only for the up-front estimate (USD)
EST = {"parser": 0.00007, "fidelity": 0.0005, "single": 0.00015, "v4": 0.0005, "edited_share": 0.6,
       "rewrite": 0.0008, "third": 0.0002, "disagree_share": 0.25}
BUNDLE = ROOT / "fidelity_verifier" / "bundle"


class CachedFidelity:
    """Replays a stored fidelity verdict inside run_tutor."""

    def __init__(self, pred):
        self.pred = pred

    def predict(self, problem, student, extraction):
        if self.pred is None:
            raise RuntimeError("fidelity verdict unavailable for this turn")
        return self.pred


class MathStage:
    """Math verification with a persistent cache keyed by the exact steps: identical step lists (for example a
    rejected rewrite under graded-edits and the quoted spans under guarded) get one shared result."""

    def __init__(self, kind: str, model: str, path: Path, budget: Budget, variant: str = "key"):
        from functools import partial
        from math_verifier.single import verify_single
        from math_verifier.v4 import verify_v4
        self.kind, self.model, self.budget, self.variant = kind, model, budget, variant
        fn = verify_single if kind == "single" else verify_v4
        self.fn = partial(fn, model=model, variant=variant)
        self.cache, self.locks, self.lock = JsonlCache(path), {}, threading.Lock()

    def __call__(self, problem, answer_key, steps, sink: list):
        key = digest([self.kind, self.model, problem, answer_key, list(steps)] + ([self.variant] if self.variant != "key" else []))
        with self.lock:
            lk = self.locks.setdefault(key, threading.Lock())
        with lk:                                         # two configs asking at once share one computation
            hit = self.cache.get(key)
            if hit is None:
                r = self.fn(problem, answer_key, list(steps))
                hit = {k: r.get(k) for k in ("verdict", "first_error_step", "step_confirmed", "confidence", "votes",
                                             "number_check_step", "cost_usd", "latency_s", "model", "backing",
                                             "extra_readings", "readings", "quote")}
                hit["api_failures"] = r.get("api_failures") or []
                if not hit["api_failures"]:              # never cache a failed call
                    self.cache.put(key, hit)
                self.budget.add(hit.get("cost_usd") or 0.0)
        sink.append(hit)
        return dict(hit)


def out_dir(split: str) -> Path:
    return OUTPUTS / "ablation" / split


# ---------------------------------------------------------------------------------------------------- stage 1

def extract_all(turns, args, budget: Budget):
    """Parser (edit mode) and fidelity verdict, once per turn, cached."""
    from extractor.extraction import hosted_extract, is_verbatim, validate, ExtractionError
    from fidelity_verifier.loader import FidelityBundle
    ext = JsonlCache(out_dir(args.split) / "extractions.jsonl")
    fid = JsonlCache(out_dir(args.split) / "fidelity.jsonl")
    local = threading.local()

    def bundle():
        if not hasattr(local, "b"):
            local.b = FidelityBundle.load(args.fidelity_bundle)
        return local.b

    def llm_cost(b):
        return sum(l.cost for l in b.external._llms.values())

    def work(t):
        if t["id"] not in ext:
            usage, t0 = {}, time.monotonic()
            try:
                cand = hosted_extract(args.parser_model, t["problem"], t["student"], allow_edits=True, usage=usage)
                err = None
            except (ValueError, RuntimeError, KeyError) as exc:   # unreadable JSON or a failed call
                cand, err = None, f"{type(exc).__name__}: {str(exc)[:160]}"
            budget.add(usage.get("cost_usd", 0.0))
            if cand is None and "RuntimeError" in (err or ""):
                return                                            # API failure: retry on the next run
            ext.put(t["id"], {"candidate": cand, "error": err, "cost_usd": usage.get("cost_usd", 0.0),
                              "latency_s": round(time.monotonic() - t0, 2)})
        e = ext.get(t["id"])
        if t["id"] in fid or e["candidate"] is None:
            return
        try:
            steps = validate(e["candidate"], t["student"])
        except ExtractionError:
            return
        if is_verbatim(steps):
            return
        b, t0 = bundle(), time.monotonic()
        before = llm_cost(b)
        try:
            pred = b.predict(t["problem"], t["student"], {"steps": [s.payload() for s in steps]})
            pred = {k: pred[k] for k in ("label", "decision_score", "threshold", "risky_step", "reasons", "version")
                    if k in pred}
        except (RuntimeError, ValueError, KeyError) as exc:
            print("fidelity failed:", type(exc).__name__, str(exc)[:120])
            return
        cost = llm_cost(b) - before
        budget.add(cost)
        fid.put(t["id"], {"pred": pred, "cost_usd": cost, "latency_s": round(time.monotonic() - t0, 2)})

    with ThreadPoolExecutor(args.workers) as pool:
        futs = [pool.submit(work, t) for t in turns if not budget.exhausted()]
        for k, f in enumerate(as_completed(futs), 1):
            f.result()
            if k % 50 == 0:
                print(f"  extraction + fidelity {k}/{len(futs)}  ledger ${budget.spent:.2f}", flush=True)
    return ext, fid


def resolve_seg(seg: str) -> str:
    if seg != "auto":
        return seg
    committed = RESULTS / "ablation" / "selection.json"         # the choice made on the dev splits, in git
    if not SELECTION.exists() and committed.exists():
        return json.loads(committed.read_text())["segmentation"]
    if not SELECTION.exists():
        raise SystemExit("v2 configs need the segmentation chosen on the dev splits first: run them there and "
                         "`python -m experiments.ablation select` (make experiments does this in order).")
    return json.loads(SELECTION.read_text())["segmentation"]


def extract_v2(turns, seg: str, need_rewrite: bool, args, budget: Budget):
    """Fine 9B segmentation or sentences (quotes only), then optionally the 27B rewrite and its fidelity verdict.
    Cached per turn in extractions_v2_<seg>.jsonl and fidelity_v2_<seg>.jsonl."""
    from extractor.extraction import ExtractionError, hosted_extract, is_verbatim, sentence_split, validate
    from extractor.rewrite import explicit_rewrite
    from fidelity_verifier.loader import FidelityBundle
    ext = JsonlCache(out_dir(args.split) / f"extractions_v2_{seg}.jsonl")
    fid = JsonlCache(out_dir(args.split) / f"fidelity_v2_{seg}.jsonl")
    local = threading.local()

    def bundle():
        if not hasattr(local, "b"):
            local.b = FidelityBundle.load(args.fidelity_bundle)
        return local.b

    def work(t):
        e = ext.get(t["id"])
        if e is None:
            usage, t0 = {}, time.monotonic()
            if seg == "sentences":
                quotes = {"steps": [{"source_quote": x.source_quote} for x in sentence_split(t["student"])]}
            else:
                try:
                    quotes = hosted_extract(args.parser_model, t["problem"], t["student"], fine=True, usage=usage)
                    validate(quotes, t["student"])
                except RuntimeError:
                    budget.add(usage.get("cost_usd", 0.0))
                    return                                         # failed call: retry next run
                except (ValueError, KeyError, ExtractionError):
                    quotes = {"steps": [{"source_quote": x.source_quote} for x in sentence_split(t["student"])]}
                    usage["fallback"] = True
            budget.add(usage.get("cost_usd", 0.0))
            e = {"quotes": quotes, "rewrite": None, "cost_usd": usage.get("cost_usd", 0.0),
                 "latency_s": round(time.monotonic() - t0, 2), "fallback": bool(usage.get("fallback"))}
            ext.put(t["id"], e)
        def steps_of(cand):
            try:
                return validate(cand, t["student"])
            except (ExtractionError, ValueError, KeyError):
                return sentence_split(t["student"])
        if need_rewrite and e.get("rewrite") is None:
            usage, t0 = {}, time.monotonic()
            steps = steps_of(e["quotes"])
            try:
                rw = explicit_rewrite(args.judge_model, t["problem"], steps, usage=usage)
            except RuntimeError:
                budget.add(usage.get("cost_usd", 0.0))
                return
            budget.add(usage.get("cost_usd", 0.0))
            e = {**e, "rewrite": rw, "rewrite_cost_usd": usage.get("cost_usd", 0.0),
                 "rewrite_latency_s": round(time.monotonic() - t0, 2),
                 "rewrite_unusable": bool(usage.get("rewrite_unusable"))}
            ext.put(t["id"], e)
        if not need_rewrite or t["id"] in fid:
            return
        steps = steps_of(e["rewrite"])
        if is_verbatim(steps):
            return
        b, t0 = bundle(), time.monotonic()
        before = sum(l.cost for l in b.external._llms.values())
        try:
            pred = b.predict(t["problem"], t["student"], {"steps": [x.payload() for x in steps]})
        except (RuntimeError, ValueError, KeyError) as exc:
            print("fidelity failed:", type(exc).__name__, str(exc)[:120])
            return
        cost = sum(l.cost for l in b.external._llms.values()) - before
        budget.add(cost)
        fid.put(t["id"], {"pred": {k: pred[k] for k in ("label", "decision_score", "threshold", "risky_step")
                                   if k in pred}, "cost_usd": cost, "latency_s": round(time.monotonic() - t0, 2)})

    with ThreadPoolExecutor(args.workers) as pool:
        futs = [pool.submit(work, t) for t in turns if not budget.exhausted()]
        for k, f in enumerate(as_completed(futs), 1):
            f.result()
            if k % 50 == 0:
                print(f"  v2 {seg} extraction{' + rewrite + fidelity' if need_rewrite else ''} {k}/{len(futs)}  "
                      f"ledger ${budget.spent:.2f}", flush=True)
    return ext, fid


# ---------------------------------------------------------------------------------------------------- stage 2

def run_config(name, turns, ext, fid, maths, args, budget: Budget):
    from controller.controller import run_tutor
    from experiments.single_call import single_call_turn
    cfg = CONFIGS[name]
    rows = JsonlCache(out_dir(args.split) / f"{name}.jsonl")
    failures = []

    def work(t):
        if t["id"] in rows:
            return
        if "single" in cfg:
            model = args.opus_model if cfg["single"] == "opus" else args.judge_model
            r = single_call_turn(t["problem"], t["reference"], t["student"], model)
            budget.add(r["cost_usd"])
            err = next((x["error"] for x in r["trace"] if x.get("stage") == "single_call_reply" and x.get("error")), None)
            if err:
                failures.append(err)
                return                                            # failed call: retry next run
            cost, lat = r["cost_usd"], r["latency_s"]
        else:
            e = ext.get(t["id"])
            if e is None:
                return
            if cfg.get("v2"):
                cand = e["quotes"] if cfg["source"] == "quotes" else e.get("rewrite")
                if cand is None:
                    return
                pre = e["cost_usd"] + (e.get("rewrite_cost_usd", 0.0) if cfg["source"] == "rewrite" else 0.0)
                pre_lat = e["latency_s"] + (e.get("rewrite_latency_s", 0.0) if cfg["source"] == "rewrite" else 0.0)
                math_stage = maths[(cfg["math"], "key+quote")]
            else:
                cand = e["candidate"] if e["candidate"] is not None else {"steps": []}
                pre, pre_lat, math_stage = e["cost_usd"], e["latency_s"], maths[(cfg["math"], "key")]
            f = fid.get(t["id"]) if cfg["policy"] == "graded-edits" else None
            calls = []
            mv = lambda p, k, s: math_stage(p, k, s, calls)
            r = run_tutor(t["problem"], t["reference"], t["student"], math_verify=mv, initial_extraction=cand,
                          fidelity=CachedFidelity(f["pred"]) if f else None, policy=cfg["policy"])
            if any(c.get("api_failures") for c in calls):
                failures.append(str(next(c["api_failures"] for c in calls if c.get("api_failures")))[:200])
                return
            cost = pre + (f["cost_usd"] if f else 0.0) + sum(c.get("cost_usd") or 0.0 for c in calls)
            lat = pre_lat + (f["latency_s"] if f else 0.0) + sum(c.get("latency_s") or 0.0 for c in calls)
        st = r.get("student_step")
        fid_stage = next((x for x in r["trace"] if x.get("stage") == "fidelity"), {})
        rows.put(t["id"], {"id": t["id"], "problem_key": t["problem_key"], "gold_first_error": t["first_error"],
                           "gold_spans": t["gold_spans"], "action": r["action"],
                           "student_step": [st["start"], st["end"]] if st else None,
                           # the parser reworded at least one step (whatever the policy then did with it)
                           "rewritten": bool(fid_stage) and fid_stage.get("status") != "verbatim_by_construction",
                           "fidelity_label": fid_stage.get("label"), "fidelity_accepted": fid_stage.get("accepted"),
                           "parser_failed": any(x.get("reason") == "invalid_or_unavailable_extraction"
                                                for x in r["trace"]),
                           "backing": (r.get("math") or {}).get("backing"), "reasoning": r.get("reasoning"),
                           "narrowed": any(x.get("stage") == "pointing" for x in r["trace"]),
                           "cost_usd": cost,
                           "latency_s": round(lat, 2)})

    workers = getattr(args, "opus_workers", 2) if cfg.get("single") == "opus" else args.workers
    with ThreadPoolExecutor(workers) as pool:
        futs = [pool.submit(work, t) for t in turns if not budget.exhausted()]
        for k, f in enumerate(as_completed(futs), 1):
            f.result()
            if k % 100 == 0:
                print(f"  {name} {k}/{len(futs)}  ledger ${budget.spent:.2f}", flush=True)
    missing = [t["id"] for t in turns if t["id"] not in rows]
    if missing:
        print(f"  WARNING: {name}: {len(missing)} of {len(turns)} turns have no row (failed calls). "
              f"First error: {failures[0] if failures else 'unknown'}. Run again to retry them.", flush=True)
    return rows


def run_ensemble(name, turns, args, budget: Budget):
    """Combine a config's rows with the single raw-text 27B call; a third raw-text reading breaks ties."""
    from controller.ensemble import combine
    from experiments.single_call import single_call_turn
    base = JsonlCache(out_dir(args.split) / f"{CONFIGS[name]['ensemble_of']}.jsonl")
    raw = JsonlCache(out_dir(args.split) / "single_27b.jsonl")
    third = JsonlCache(out_dir(args.split) / "third_27b.jsonl")
    rows = JsonlCache(out_dir(args.split) / f"{name}.jsonl")
    lock = threading.Lock()

    def third_reading(t):
        with lock:
            hit = third.get(t["id"])
        if hit is None:
            r = single_call_turn(t["problem"], t["reference"], t["student"], args.judge_model, temperature=0.7)
            budget.add(r["cost_usd"])
            if any(x.get("error") for x in r["trace"] if x.get("stage") == "single_call_reply"):
                return None
            st = r.get("student_step")
            hit = {"action": r["action"], "student_step": [st["start"], st["end"]] if st else None,
                   "cost_usd": r["cost_usd"], "latency_s": r["latency_s"]}
            third.put(t["id"], hit)
        return hit

    def work(t):
        if t["id"] in rows or t["id"] not in base or t["id"] not in raw:
            return
        b, a = base.get(t["id"]), raw.get(t["id"])
        used = {}

        def tb():
            h = third_reading(t)
            used["third"] = h
            return h
        turn, info = combine(b, a, tb)
        h = used.get("third")
        if "third" in used and h is None:
            return                                                # third call failed: retry next run
        cost = b["cost_usd"] + a["cost_usd"] + (h["cost_usd"] if h else 0.0)
        lat = max(b["latency_s"], a["latency_s"]) + (h["latency_s"] if h else 0.0)   # the two run in parallel
        rows.put(t["id"], {**b, "action": turn["action"], "student_step": turn["student_step"],
                           "ensemble": info["route"], "cost_usd": cost, "latency_s": round(lat, 2)})

    with ThreadPoolExecutor(args.workers) as pool:
        for f in as_completed([pool.submit(work, t) for t in turns if not budget.exhausted()]):
            f.result()
    missing = sum(t["id"] not in rows for t in turns)
    if missing:
        print(f"  WARNING: {name}: {missing} turns have no row yet (base or raw rows missing, or a failed call).")
    return rows


def select(args):
    """Choose the v2 segmentation on the dev splits only: higher pooled correct-action rate of the quotes-only
    LLM config; a tie goes to the fine 9B segmentation."""
    good, n = {}, {}
    for seg in ("fine", "sentences"):
        good[seg] = n[seg] = 0
        for split in DEV_SPLITS:
            d = OUTPUTS / "ablation" / split / f"v2seg_{seg}.jsonl"
            if not d.exists():
                raise SystemExit(f"Run v2seg_fine and v2seg_sentences on {split} first.")
            rows = JsonlCache(d).data.values()
            good[seg] += sum(outcome(r) in GOOD for r in rows)
            n[seg] += len(rows)
    rate = {k: good[k] / max(n[k], 1) for k in good}
    choice = "sentences" if rate["sentences"] > rate["fine"] else "fine"
    out = {"segmentation": choice, "dev_splits": list(DEV_SPLITS), "correct_action": rate, "turns": n}
    write_json(SELECTION, out)
    write_json(RESULTS / "ablation" / "selection.json", out)
    print(json.dumps(out, indent=1))


def estimate(n, names, args) -> float:
    hard = str(getattr(args, "split", "")).startswith("hard_")
    base = _estimate(n, [c for c in names if c != "single_opus"], args) * (HARD_FACTOR if hard else 1)
    if "single_opus" in names:
        from math_verifier.llm import REQUIRED_REASONING_TOKENS
        base += n * call_cost(args.opus_model, 4400 if hard else 1100, 250 + REQUIRED_REASONING_TOKENS)
    return base


def _estimate(n, names, args) -> float:
    pipe = [c for c in names if c in V1]
    total = 0.0
    v2 = [c for c in names if c in V2]
    if v2:
        segs = {CONFIGS[c]["seg"] for c in v2}
        total += n * EST["parser"] * len(segs)
        if any(CONFIGS[c]["source"] == "rewrite" for c in v2):
            total += n * (EST["rewrite"] + EST["fidelity"])
        total += n * sum(EST[k] for k in {CONFIGS[c]["math"] for c in v2}) * 2.5
    if any(c in ENS for c in names):
        total += n * (EST["single"] + EST["third"] * EST["disagree_share"])
    if pipe:
        total += n * (EST["parser"] + EST["fidelity"] * EST["edited_share"])
        kinds = {CONFIGS[c]["math"] for c in pipe}
        total += n * 2 * sum(EST[k] for k in kinds)          # quoted spans and rewrites are separate step lists
    for c in names:
        if CONFIGS[c].get("single") == "judge":
            total += n * call_cost(args.judge_model, 1100, 200)
        elif CONFIGS[c].get("single") == "opus":
            pass                                                  # estimated in estimate()
    return total


def run(args):
    if not os.getenv("OPENROUTER_API_KEY"):
        sys.exit("Set OPENROUTER_API_KEY (in .env or the environment).")
    apply_hard(args.split)
    names = {"all": list(CONFIGS), "v1": V1 + ["single_27b", "single_opus"], "v2": V2 + ENS + ["single_27b"],
             "v2dev": ["v2seg_fine", "v2seg_sentences", "single_27b"],
             "hard": HARD_CONFIGS}.get(args.configs) or args.configs.split(",")
    if any(c in ENS for c in names) and "single_27b" not in names:
        names.append("single_27b")                                 # the ensembles need its rows
    for c in [CONFIGS[c].get("ensemble_of") for c in names if c in ENS]:
        if c not in names:
            names.append(c)
    for m in (args.parser_model, args.judge_model) + ((args.opus_model,) if "single_opus" in names else ()):
        require(m)
    turns = [as_turn(it) for it in load_split(args.split)][: args.limit]
    budget = Budget()
    budget.check(estimate(len(turns), names, args), f"ablation {args.split}: {len(turns)} turns x {len(names)} configs",
                 args.force)
    start = budget.spent
    ext = fid = None
    if any(c in V1 for c in names):
        print("Stage 1: parser and fidelity verdicts", flush=True)
        ext, fid = extract_all(turns, args, budget)
    v2ext = {}
    for seg in sorted({resolve_seg(CONFIGS[c]["seg"]) for c in names if c in V2}):
        rw = any(CONFIGS[c]["source"] == "rewrite" and resolve_seg(CONFIGS[c]["seg"]) == seg for c in names if c in V2)
        print(f"Stage 1 (v2): {seg} segmentation{' + 27B rewrite + fidelity' if rw else ''}", flush=True)
        v2ext[seg] = extract_v2(turns, seg, rw, args, budget)
    maths = {(k, v): MathStage(k, args.judge_model, out_dir(args.split) /
                               (f"math_{k}.jsonl" if v == "key" else f"math_{k}_quote.jsonl"), budget, v)
             for k in ("single", "v4") for v in ("key", "key+quote")}
    order = [n for n in names if n not in ENS] + [n for n in names if n in ENS]
    for name in order:
        print(f"Stage 2: {name} ({CONFIGS[name]['label']})", flush=True)
        if name in ENS:
            run_ensemble(name, turns, args, budget)
        elif name in V2:
            e, f = v2ext[resolve_seg(CONFIGS[name]["seg"])]
            run_config(name, turns, e, f, maths, args, budget)
        else:
            run_config(name, turns, ext, fid, maths, args, budget)
    budget.record_run(f"ablation {args.split} {','.join(names)}", budget.spent - start)
    print(f"Done. This run: ${budget.spent - start:.2f}; ledger ${budget.spent:.2f} of ${budget.limit:.0f}. "
          "Run again to retry failed calls; then: python -m experiments.ablation score --split", args.split)


# ---------------------------------------------------------------------------------------------------- scoring

def score(args):
    d = out_dir(args.split)
    turns = {t["id"] for t in map(as_turn, load_split(args.split))}
    at = teacher_sets() if args.split in ("tune", "calibrate", "test") else None
    res, rows_by = {}, {}
    for name in CONFIGS:
        p = d / f"{name}.jsonl"
        if not p.exists():
            continue
        rows = [r for r in JsonlCache(p).data.values() if r["id"] in turns]
        rows_by[name] = {r["id"]: r for r in rows}
        m = summarize(rows, at)
        rw = [r for r in rows if r.get("rewritten")]
        m["rewritten_turns"] = summarize(rw, at) if rw else {"n": 0}
        m["complete"] = len(rows) == len(turns)
        m["label"] = CONFIGS[name]["label"]
        res[name] = m
    common = set.intersection(*[set(v) for v in rows_by.values()]) if rows_by else set()
    ref = "full" if "full" in rows_by else None
    if ref:
        ok = lambda name, i: outcome(rows_by[name][i]) in GOOD
        ids = sorted(common)
        for name in rows_by:
            if name != ref:
                res[name]["vs_full_pipeline"] = mcnemar([ok(name, i) for i in ids], [ok(ref, i) for i in ids])
    if "single_27b" in rows_by:
        okk = lambda name, i: outcome(rows_by[name][i]) in GOOD
        for name in rows_by:
            if name != "single_27b":
                ids = sorted(set(rows_by[name]) & set(rows_by["single_27b"]))
                res[name]["vs_single_27b"] = mcnemar([okk(name, i) for i in ids], [okk("single_27b", i) for i in ids])
    for name in res:
        rows = list(rows_by[name].values())
        if any("ensemble" in r for r in rows):
            from collections import Counter
            res[name]["ensemble_routes"] = dict(Counter(r.get("ensemble") for r in rows))
        if any(r.get("narrowed") for r in rows):
            res[name]["narrowed_corrections"] = sum(bool(r.get("narrowed")) for r in rows)
    out = RESULTS / "ablation" / args.split
    write_json(out / "metrics.json", {"split": args.split, "turns": len(turns), "paired_turns": len(common),
                                      "configs": res})
    for name, by in rows_by.items():                            # ids and actions only, no student text
        with (out / f"{name}_rows.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "gold_first_error_0based", "action", "pointed_span", "outcome", "rewritten",
                        "fidelity_label", "backing", "cost_usd"])
            for i, r in sorted(by.items()):
                w.writerow([i, r["gold_first_error"], r["action"], r["student_step"], outcome(r), r.get("rewritten"),
                            r.get("fidelity_label"), r.get("backing"), round(r["cost_usd"], 6)])
    print(table({args.split: res}))


def table(by_split: dict) -> str:
    L = ["| config | set | correct action | wrong corrections | clarify | missed | cost / turn | vs one 27B call (p) |",
         "|---|---|---|---|---|---|---|---|"]
    for name in CONFIGS:
        for split, res in by_split.items():
            m = res.get(name)
            if not m or not m.get("n"):
                continue
            ci = m["correct_action_ci95"]
            vs = m.get("vs_single_27b")
            vs_text = "" if not vs else "{} v {} ({:.3g})".format(vs["only_first"], vs["only_second"], vs["p"])
            L.append(f"| {CONFIGS[name]['label']} | {split} ({m['n']}{'' if m.get('complete', True) else ', partial'}) | "
                     f"{100 * m['correct_action']:.1f}% [{100 * ci[0]:.0f}, {100 * ci[1]:.0f}] | "
                     f"{100 * m['wrong_corrections']:.1f}% | {100 * m['clarify']:.1f}% | {100 * m['missed']:.1f}% | "
                     f"${m['cost_per_turn_usd']:.5f} | "
                     f"{vs_text} |")
    return "\n".join(L)


def report(args):
    by, hard = {}, {}
    for p in sorted((RESULTS / "ablation").glob("*/metrics.json")):
        (hard if p.parent.name.startswith("hard_") else by)[p.parent.name] = json.loads(p.read_text())["configs"]
    if hard:
        md = ("# Hard mode: competition problems (ProcessBench MATH, OlympiadBench, Omni-MATH)\n\n"
              "Answer keys are each problem's official worked solution from its source dataset. Final answers are "
              "compared symbolically, the number check is off, and the fidelity verifier (trained on grade-school "
              "rewrites) is outside its training distribution. 'vs one 27B call': exact McNemar on paired turns."
              "\n\n" + table(hard) + "\n")
        (RESULTS / "ablation" / "hard_summary.md").write_text(md)
        print(md)
    absent = [f"{CONFIGS[n]['label']} ({s})" for s, res in by.items() for n in CONFIGS if not res.get(n, {}).get("n")]
    md = ("# Ablations\n\nEvery row ends in the same controller head. Brackets: 95% bootstrap intervals over "
          "problems. 'vs one 27B call': turns only this config got right v turns only the single raw-text 27B "
          "call got right, exact McNemar p.\n\n" + table(by) + "\n")
    if (RESULTS / "ablation" / "selection.json").exists():
        sel = json.loads((RESULTS / "ablation" / "selection.json").read_text())
        md += (f"\nv2 segmentation chosen on the dev splits: **{sel['segmentation']}** "
               f"(correct action {', '.join(f'{k} {100 * v:.1f}%' for k, v in sel['correct_action'].items())}).\n")
    if absent:
        md += "\n**Not run or no rows:** " + ", ".join(absent) + "\n"
    (RESULTS / "ablation" / "summary.md").write_text(md)
    print(md)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("run", "score", "report", "select"))
    ap.add_argument("--split", default="test", choices=("test", "pb_held", "mr_test", "mr_reserve", "calibrate", "pb_dev")
                    + HARD_SPLITS + tuple(f"{h}_dev" for h in HARD_SPLITS))
    ap.add_argument("--configs", default="all", help="comma-separated names, or all / v1 / v2 / v2dev: "
                    + ", ".join(CONFIGS))
    ap.add_argument("--parser-model", default=DEFAULTS["parser"])
    ap.add_argument("--judge-model", default=DEFAULTS["judge"])
    ap.add_argument("--opus-model", default=os.environ.get("TV_OPUS_MODEL", DEFAULTS["opus"]))
    ap.add_argument("--fidelity-bundle", type=Path, default=BUNDLE)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--opus-workers", type=int, default=2, help="parallel Opus calls (new OpenRouter accounts are rate-limited)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--force", action="store_true", help="run even if the estimate exceeds the budget")
    a = ap.parse_args(argv)
    {"run": run, "score": score, "report": report, "select": select}[a.cmd](a)


if __name__ == "__main__":
    main()
