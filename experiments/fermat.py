"""FERMAT: tutoring on handwritten solutions read by a vision model, and what the fidelity verifier adds there.

    python -m experiments.fermat plan                  # cost of every phase; spends nothing
    python -m experiments.fermat dev                   # phases 1-3 on fid_train/dev; ends with the dev choices
    python -m experiments.fermat test                  # freeze the plan, run the test split once, write the report

Phases (every model output is cached by content in experiments/outputs/fermat/, so nothing is ever paid twice):
  1 read       two candidate readers transcribe the dev images; the one closer to FERMAT's LaTeX (1 - similarity of
               normalized text) is chosen; it then reads every split, and the other reader reads dev and test again,
               so the two readings can be compared
  2 rewrite    the reading is split into steps (fine 9B prompt) and rewritten three ways: "tidy" (OCR cleanup, 27B),
               "careful" (spell out calculations, 27B) and the 9B parser's own edit mode
  3 fidelity   rewrites of flawed solutions get automatic labels from where the planted mistake is: a rewrite that
               loses the mistake the reading had (or brings in the original, correct numbers) is UNFAITHFUL; one that
               keeps it and invents no numbers is FAITHFUL; anything else is left out. Grade-school labels + FERMAT
               fid_train/dev labels retrain the fidelity verifier (bundle_fermat/); both verifiers are scored on the
               grade-school test and the FERMAT test. A hand-check sheet measures the automatic labels.
  4 pipeline   configurations below on dev; "the pipeline" is chosen on dev; then the test split once
  configs      gold        FERMAT's own transcription, quoted steps, one 27B reading (upper bound on reading)
               ocr         the reading, quoted steps, one reading
               tidy_trust  the reading cleaned up by the 27B, graded as written
               tidy_ver    cleaned up, graded only where the shipped fidelity verifier approves
               tidy_ver_ft cleaned up, graded only where the retrained verifier approves
               tidy_ver_ft_reread   + ask instead of correcting when the two readings disagree on the step's numbers
               tidy_ver_ft_math     + the math verifier (v4) instead of one reading
               single_27b, single_opus   one call on the reading (raw text), the action and a quote
               opus_image  one Opus call that sees the page and the numbered reading, picks the action and a line
"""
from __future__ import annotations
import argparse, csv, difflib, hashlib, json, os, re, shutil, subprocess, sys, threading, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from experiments.common import (Budget, GOOD, JsonlCache, OUTPUTS, RESULTS, ROOT, digest, mcnemar, outcome,
                                summarize, write_json)
from experiments.models import DEFAULTS, call_cost, require

OUT, RES = OUTPUTS / "fermat", RESULTS / "fermat"
PLAN = RES / "plan.json"
READERS = [m.strip() for m in os.environ.get("TV_FERMAT_READERS",
                                             "google/gemini-2.5-flash-lite,qwen/qwen2.5-vl-32b-instruct").split(",")]
READ_SYSTEM = """You transcribe a student's handwritten math solution from an image. Copy exactly what is written,
line by line: one output line for each written line. Write math in plain LaTeX without $ signs. Keep every mistake
exactly as written; leave out crossed-out text. Do not solve, correct, complete or explain anything. Transcribe only
the student's solution, not the printed question. Output the transcription and nothing else."""
IMAGE_SYSTEM = """You are a math tutor looking at a photo of a student's handwritten solution. You are given the
problem, an answer key (one correct solution), and a transcription of the student's solution with numbered lines,
which may contain transcription errors: trust the image over the transcription.

Decide what to tell the student: CONFIRM when no step of the student's work is wrong; CORRECT when you can point at
the FIRST wrong line; CLARIFY when you cannot tell. A correct method that differs from the key is not wrong; a later
line that only carries forward an earlier mistake is not the first wrong line.
Return one JSON object and nothing else: {"action": "CONFIRM" | "CORRECT" | "CLARIFY", "line": n or null}"""
CONFIGS = {
    "gold": dict(label="FERMAT transcription, quoted steps (upper bound)", text="gold", graded="quotes"),
    "ocr": dict(label="the reading, quoted steps", text="ocr", graded="quotes"),
    "tidy_trust": dict(label="reading cleaned up, cleanup trusted", text="ocr", graded="tidy", gate=None),
    "tidy_ver": dict(label="reading cleaned up, shipped fidelity verifier", text="ocr", graded="tidy", gate="shipped"),
    "tidy_ver_ft": dict(label="reading cleaned up, retrained fidelity verifier", text="ocr", graded="tidy", gate="ft"),
    "tidy_ver_ft_reread": dict(label="+ ask when the two readings disagree", text="ocr", graded="tidy", gate="ft",
                               reread=True),
    "tidy_ver_ft_math": dict(label="+ math verifier (v4) instead of one reading", text="ocr", graded="tidy", gate="ft",
                             math="v4"),
    "single_27b": dict(label="one 27B call on the reading", single="judge"),
    "single_opus": dict(label="one Opus call on the reading", single="opus"),
    "opus_image": dict(label="one Opus call on the image", single="image"),
}
PIPELINE_CANDIDATES = ["ocr", "tidy_trust", "tidy_ver", "tidy_ver_ft", "tidy_ver_ft_reread", "tidy_ver_ft_math"]
BUNDLES = {"shipped": ROOT / "fidelity_verifier" / "bundle", "ft": ROOT / "fidelity_verifier" / "bundle_fermat"}
FID_CACHE = ROOT / "fidelity_verifier" / "runs" / "llm_cache"          # shared with fidelity training
EST = {"read": 0.0015, "parser": 0.0002, "rewrite": 0.0015, "fidelity": 0.0008, "single": 0.0005, "v4": 0.0015,
       "opus_text": 0.013, "opus_image": 0.022}          # Opus: about $0.013 per hard-mode turn; images add a page
OPUS_CONFIGS = ("single_opus", "opus_image")             # test split only: the dev choices do not need them


def hard_env():
    os.environ.update({"TV_ANSWER_MATCH": "symbolic", "TV_NUMBER_CHECK": "off", "TV_MAX_STEPS": "80",
                       "TV_PARSER_MAX_TOKENS": "8000"})
    os.environ.setdefault("TV_FIDELITY_CACHE_DIR", str(FID_CACHE))


def sim(a: str, b: str) -> float:
    from data.fermat import norm
    return difflib.SequenceMatcher(None, norm(a), norm(b), autojunk=False).ratio()


def run_pool(fn, xs, workers, budget, what):
    with ThreadPoolExecutor(workers) as pool:
        futs = [pool.submit(fn, x) for x in xs if not budget.exhausted()]
        for k, f in enumerate(as_completed(futs), 1):
            f.result()
            if k % 50 == 0:
                print(f"  {what} {k}/{len(futs)}  ledger ${budget.spent:.2f}", flush=True)


# ---------------------------------------------------------------------------------------------------- phase 1: reading

def read_all(items, models, budget, workers):
    from math_verifier.llm import complete_image
    cache = JsonlCache(OUT / "readings.jsonl")

    def work(job):
        it, model = job
        img = (ROOT / it["image"]).read_bytes()
        key = digest([model, hashlib.sha1(img).hexdigest(), READ_SYSTEM])
        if key in cache:
            return
        try:
            text, meta = complete_image(model, READ_SYSTEM, "Transcribe the student's solution.", img,
                                        max_tokens=3000, temperature=0.0)
        except RuntimeError as exc:
            print("  read failed:", str(exc)[:140])
            return
        budget.add(meta.get("cost_usd") or 0.0)
        if text.strip():
            cache.put(key, {"text": text.strip(), "cost_usd": meta.get("cost_usd") or 0.0})
    run_pool(work, [(it, m) for it in items for m in models], workers, budget, "reading")
    return cache


def reading(it, model, cache):
    img = (ROOT / it["image"]).read_bytes()
    hit = cache.get(digest([model, hashlib.sha1(img).hexdigest(), READ_SYSTEM]))
    return hit["text"] if hit else None


def choose_reader(dev, cache) -> dict:
    scores = {}
    for m in READERS:
        errs = [1 - sim(r, it["written"]) for it in dev if (r := reading(it, m, cache))]
        scores[m] = {"read": len(errs), "mean_transcription_error": round(sum(errs) / len(errs), 4) if errs else None}
    ok = {m: s for m, s in scores.items() if s["mean_transcription_error"] is not None}
    if not ok:
        sys.exit("No reader produced any transcription on dev; check the model ids (python -m experiments.models vl).")
    best = min(ok, key=lambda m: ok[m]["mean_transcription_error"])
    other = next((m for m in READERS if m != best), best)
    out = {"reader": best, "second_reader": other, "dev": scores}
    write_json(OUT / "reader.json", out)
    write_json(RES / "reading.json", out)
    print("Reader chosen on dev:", json.dumps(out, indent=1))
    return out


# ---------------------------------------------------------------------------------------------------- turns

def line_spans(text: str) -> list[tuple[int, int]]:
    spans, c = [], 0
    for line in text.split("\n"):
        a = text.index(line, c) if line else c
        if line.strip():
            spans.append((a, a + len(line)))
        c = a + len(line) + 1
    return spans


def gold_span(it, text: str):
    """Where the labelled wrong line of FERMAT's transcription sits in this text: the best-matching line, if it is
    similar enough (0.5), else None."""
    if it["first_error"] is None:
        return None
    target = it["written_lines"][it["first_error"]]
    best, score = None, 0.0
    for a, b in line_spans(text):
        s = sim(text[a:b], target)
        if s > score:
            best, score = (a, b), s
    return best if score >= 0.5 else None


def turn(it, text: str) -> dict | None:
    """A scored turn on this student text, or None when the labelled wrong line cannot be found in it."""
    span = gold_span(it, text)
    if it["first_error"] is not None and span is None:
        return None
    return {**it, "student": text, "gold_first_error": None if span is None else 0, "gold_spans": [span] if span else []}


# ---------------------------------------------------------------------------------------------------- phase 2: rewrites

def segment_and_rewrite(items, texts, budget, workers, parser, judge):
    """Fine 9B segmentation of each reading, then three rewrites. Cached."""
    from extractor.extraction import ExtractionError, hosted_extract, sentence_split, validate
    from extractor.rewrite import explicit_rewrite
    seg, rw = JsonlCache(OUT / "segments.jsonl"), JsonlCache(OUT / "rewrites.jsonl")

    def steps_of(cand, text):
        try:
            return validate(cand, text)
        except (ExtractionError, ValueError, KeyError):
            return sentence_split(text)

    def work(it):
        text = texts.get(it["id"])
        if not text:
            return
        k = digest([parser, text])
        if k not in seg:
            usage = {}
            try:
                cand = hosted_extract(parser, it["problem"], text, fine=True, usage=usage)
                validate(cand, text)
            except RuntimeError:
                return
            except (ValueError, KeyError, ExtractionError):
                cand = {"steps": [{"source_quote": s.source_quote} for s in sentence_split(text)]}
            budget.add(usage.get("cost_usd", 0.0))
            seg.put(k, {"quotes": cand, "cost_usd": usage.get("cost_usd", 0.0)})
        steps = steps_of(seg.get(k)["quotes"], text)
        for style in ("tidy", "careful", "parser9b"):
            rk = digest([style, judge if style != "parser9b" else parser, text, it["problem"]])
            if rk in rw:
                continue
            usage = {}
            try:
                if style == "parser9b":
                    cand = hosted_extract(parser, it["problem"], text, allow_edits=True, usage=usage)
                    validate(cand, text)
                else:
                    cand = explicit_rewrite(judge, it["problem"], steps, usage=usage, style=style)
            except RuntimeError:
                continue
            except (ValueError, KeyError, ExtractionError):
                continue                                          # an edit-mode reply that is not a partition
            budget.add(usage.get("cost_usd", 0.0))
            rw.put(rk, {"candidate": cand, "cost_usd": usage.get("cost_usd", 0.0)})
    run_pool(work, items, workers, budget, "segment + rewrite")
    return seg, rw


def get_rewrite(rw, style, it, text, parser, judge):
    return rw.get(digest([style, judge if style != "parser9b" else parser, text, it["problem"]]))


# ---------------------------------------------------------------------------------------------------- phase 3: fidelity

def auto_label(it, ocr: str, rewrite: str) -> str | None:
    """FAITHFUL / UNFAITHFUL from the planted mistake, or None (left out). Flawed solutions only."""
    from data.fermat import first_changed_line, lines, norm
    from fidelity_verifier.verifier import numbers
    if it["first_error"] is None:
        return None
    key_l, wr_l = lines(it["reference"]), lines(it["written"])
    sm = difflib.SequenceMatcher(None, [norm(x) for x in key_l], [norm(x) for x in wr_l], autojunk=False)
    orig, pert = set(), set()
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "equal":
            orig |= numbers(" ".join(key_l[i1:i2]))
            pert |= numbers(" ".join(wr_l[j1:j2]))
            break
    err, right = pert - orig, orig - pert
    if it.get("error_numbers"):                                   # FERMAT highlighted exactly what changed
        from fractions import Fraction
        marked = {Fraction(x) for x in it["error_numbers"]}
        err, right = (marked - orig) or err, right
    if not err and not right:
        return None
    n_ocr, n_rw = numbers(ocr), numbers(rewrite)
    seen_err = err & n_ocr
    if err and not seen_err:
        return None                                               # the reading itself lost the mistake
    if (seen_err - n_rw) or ((right - n_ocr) & n_rw):
        return "UNFAITHFUL"                                       # the mistake is gone, or the right numbers appear
    if n_rw - n_ocr - numbers(it["problem"]):
        return None                                               # invented numbers: not a clean case either way
    return "FAITHFUL"


def render(cand) -> str:
    from fidelity_verifier.verifier import parse_steps
    steps = parse_steps(cand)
    return "\n\n".join(f"{s['id']}: {s['text']}\nSource quote: {s['source_quote']}" for s in steps)


def fidelity_data(items, texts, rw, parser, judge):
    """Labeled FERMAT rewrites in the fidelity CSV format, merged with the grade-school labels for retraining."""
    from extractor.extraction import is_verbatim, validate
    split_name = {"fid_train": "train", "dev": "dev", "test": "test"}
    rows, pairs, stats = [], [], Counter()
    for it in items:
        text = texts.get(it["id"])
        if not text:
            continue
        for style in ("tidy", "careful", "parser9b"):
            hit = get_rewrite(rw, style, it, text, parser, judge)
            if not hit:
                continue
            try:
                steps = validate(hit["candidate"], text)
            except Exception:
                continue
            if is_verbatim(steps):
                stats["unchanged"] += 1
                continue
            label = auto_label(it, text, " ".join(s.text for s in steps))
            stats[f"{style}:{label}"] += 1
            if label is None:
                continue
            pid = digest([it["id"], style])[:24]
            rows.append({"pair_id": pid, "problem": it["problem"], "student": text,
                         "candidate_steps": render({"steps": [s.payload() for s in steps]}), "label": label})
            pairs.append({"pair_id": pid, "problem_id": it["problem_key"], "split": split_name[it["split"]],
                          "kind": f"fermat_{style}", "source": "fermat"})
    dest = ROOT / "data" / "fidelity" / "fermat"
    (dest / "exports").mkdir(parents=True, exist_ok=True)
    (dest / "prepared").mkdir(parents=True, exist_ok=True)
    with (dest / "exports" / "fidelity_annotation_2000_labeled.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["pair_id", "problem", "student", "candidate_steps", "label"])
        w.writeheader()
        w.writerows(rows)
    with (dest / "prepared" / "fidelity_pairs.jsonl").open("w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p) + "\n")
    combined = ROOT / "data" / "fidelity" / "combined"
    gs = ROOT / "data" / "fidelity" / "raw"
    (combined / "exports").mkdir(parents=True, exist_ok=True)
    (combined / "prepared").mkdir(parents=True, exist_ok=True)
    all_rows, fields = list(rows), ["pair_id", "problem", "student", "candidate_steps", "label"]
    if (gs / "exports" / "fidelity_annotation_2000_labeled.csv").exists():
        with (gs / "exports" / "fidelity_annotation_2000_labeled.csv").open(encoding="utf-8-sig", newline="") as f:
            r = csv.DictReader(f)
            gs_rows = list(r)
            fields = list(dict.fromkeys(list(r.fieldnames or []) + fields))
        all_rows = gs_rows + all_rows
    else:
        print("WARNING: no grade-school labels in data/fidelity/raw/: retraining on FERMAT labels alone.")
    with (combined / "exports" / "fidelity_annotation_2000_labeled.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_rows)
    gs_pairs = (gs / "prepared" / "fidelity_pairs.jsonl")
    with (combined / "prepared" / "fidelity_pairs.jsonl").open("w", encoding="utf-8") as f:
        if gs_pairs.exists():
            f.write(gs_pairs.read_text(encoding="utf-8").rstrip("\n") + "\n")
        for p in pairs:
            f.write(json.dumps(p) + "\n")
    sheet = OUT / "handcheck.csv"
    import random
    rng = random.Random(224)
    sample = rng.sample(rows, min(150, len(rows)))
    with sheet.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["pair_id", "student", "candidate_steps", "auto_label", "your_label"])
        w.writeheader()
        for r in sample:
            w.writerow({"pair_id": r["pair_id"], "student": r["student"], "candidate_steps": r["candidate_steps"],
                        "auto_label": r["label"], "your_label": ""})
    report = {"labels": dict(stats), "rows": len(rows),
              "by_split": dict(Counter(p["split"] for p in pairs)),
              "by_label": dict(Counter(r["label"] for r in rows)), "handcheck_sheet": str(sheet.relative_to(ROOT))}
    write_json(RES / "fidelity_data.json", report)
    print(json.dumps(report, indent=1))
    return rows, pairs


def train_fidelity():
    cmd = [sys.executable, "-m", "fidelity_verifier.train.run", "--data", str(ROOT / "data" / "fidelity" / "combined"),
           "--runs", str(ROOT / "fidelity_verifier" / "runs"), "--no-nli", "--no-code"]
    print("Retraining the fidelity verifier on grade-school + FERMAT labels:", " ".join(cmd[2:]), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)
    run = Path((ROOT / "fidelity_verifier" / "runs" / "run_path.txt").read_text())
    dest = BUNDLES["ft"]
    shutil.rmtree(dest, ignore_errors=True)
    shutil.copytree(run / "verifier_bundle", dest)
    for name in ("test_metrics.json", "variants.csv", "summary.md", "rules_report.json"):
        if (run / name).exists():
            shutil.copy(run / name, RES / f"fidelity_retrained_{name}")
    print("Retrained bundle installed at", dest)


def score_verifiers(rows, pairs):
    """Both verifiers on the labeled FERMAT test rewrites (their judge replies are cached by the training run)."""
    from fidelity_verifier.loader import FidelityBundle
    test_ids = {p["pair_id"] for p in pairs if p["split"] == "test"}
    test = [r for r in rows if r["pair_id"] in test_ids]
    out = {}
    for name, path in BUNDLES.items():
        if not (path / "policy.json").exists():
            continue
        b = FidelityBundle.load(path)
        cache = JsonlCache(OUT / f"fidelity_eval_{name}.jsonl")
        tp = fp = P = N = 0
        for r in test:
            if r["pair_id"] not in cache:
                try:
                    pred = b.predict(r["problem"], r["student"], r["candidate_steps"])
                except RuntimeError:
                    continue
                cache.put(r["pair_id"], {"label": pred["label"]})
            ok = cache.get(r["pair_id"])["label"] == "FAITHFUL"
            if r["label"] == "FAITHFUL":
                P += 1
                tp += ok
            else:
                N += 1
                fp += ok
        out[name] = {"faithful_approved": f"{tp}/{P}", "unfaithful_approved": f"{fp}/{N}",
                     "precision": round(tp / (tp + fp), 4) if tp + fp else None}
    write_json(RES / "fidelity_fermat_test.json", out)
    print("Fidelity verifiers on FERMAT test rewrites:", json.dumps(out, indent=1))
    return out


# ---------------------------------------------------------------------------------------------------- phase 4: pipeline

def image_turn(it, text, model):
    from controller.head import act
    from math_verifier.llm import complete_image
    numbered = "\n".join(f"{i}. {text[a:b]}" for i, (a, b) in enumerate(line_spans(text), 1))
    msg = (f"PROBLEM\n{it['problem']}\n\nANSWER KEY\n{it['reference']}\n\nTRANSCRIPTION (numbered lines)\n{numbered}")
    t0 = time.monotonic()
    try:
        reply, meta = complete_image(model, IMAGE_SYSTEM, msg, (ROOT / it["image"]).read_bytes(), max_tokens=600,
                                     temperature=0.0)
    except RuntimeError as exc:
        return {"error": str(exc)[:200]}
    from experiments.single_call import parse
    d = parse(reply) or {}
    spans = line_spans(text)
    n = d.get("line")
    quote = text[spans[n - 1][0]:spans[n - 1][1]] if isinstance(n, int) and 1 <= n <= len(spans) else None
    r = act(text, {"action": d.get("action"), "quote": quote})
    r["cost_usd"], r["latency_s"] = meta.get("cost_usd") or 0.0, round(time.monotonic() - t0, 2)
    return r


def run_split(split, args, budget, selection):
    from controller.controller import run_tutor
    from data import fermat as D
    from experiments.ablation import CachedFidelity, MathStage
    from experiments.single_call import single_call_turn
    from fidelity_verifier.loader import FidelityBundle
    reader, second = selection["reader"], selection["second_reader"]
    items = D.load(split)
    rc = read_all(items, [reader, second], budget, args.workers)
    texts = {it["id"]: reading(it, reader, rc) for it in items}
    texts2 = {it["id"]: reading(it, second, rc) for it in items}
    seg, rw = segment_and_rewrite(items, texts, budget, args.workers, args.parser_model, args.judge_model)
    d = OUT / split
    maths = {k: MathStage(k, args.judge_model, d / f"math_{k}_quote.jsonl", budget, "key+quote") for k in ("single", "v4")}
    fid = {g: JsonlCache(d / f"fidelity_{g}.jsonl") for g in BUNDLES}
    local = threading.local()

    def bundle(g):
        if not hasattr(local, g):
            setattr(local, g, FidelityBundle.load(BUNDLES[g]))
        return getattr(local, g)

    names = [n for n in CONFIGS if n in args.configs.split(",")] if args.configs != "all" else list(CONFIGS)
    if split != "test":
        names = [n for n in names if n not in OPUS_CONFIGS]
    if not (BUNDLES["ft"] / "policy.json").exists():
        names = [n for n in names if CONFIGS[n].get("gate") != "ft"]
        print("No retrained bundle yet: skipping the configs that use it.")
    rows = {n: JsonlCache(d / f"{n}.jsonl") for n in names}
    audit = Counter()

    def work(it):
        ocr = texts.get(it["id"])
        for n in names:
            cfg = CONFIGS[n]
            if it["id"] in rows[n]:
                continue
            text = "\n".join(it["written_lines"]) if cfg.get("text") == "gold" else ocr
            if not text:
                continue
            t = turn(it, text)
            if t is None:
                audit[f"{n}: labelled line not found in the text"] += 1
                continue
            calls, extra = [], 0.0
            if "single" in cfg:
                if cfg["single"] == "image":
                    r = image_turn(it, text, args.opus_model)
                else:
                    r = single_call_turn(it["problem"], it["reference"], text,
                                         args.opus_model if cfg["single"] == "opus" else args.judge_model)
                    if any(x.get("error") for x in r["trace"] if x.get("stage") == "single_call_reply"):
                        r = {"error": "call failed"}
                if r.get("error"):
                    continue
                budget.add(r["cost_usd"])
                cost = r["cost_usd"]
            else:
                s = seg.get(digest([args.parser_model, text]))
                if cfg["graded"] == "quotes" and cfg.get("text") == "gold":
                    cand = {"steps": [{"source_quote": x} for x in it["written_lines"]]}
                elif cfg["graded"] == "quotes":
                    if not s:
                        continue
                    cand = s["quotes"]
                else:
                    h = get_rewrite(rw, "tidy", it, text, args.parser_model, args.judge_model)
                    if not h:
                        continue
                    cand, extra = h["candidate"], h["cost_usd"]
                pred = None
                if cfg.get("gate"):
                    g = cfg["gate"]
                    if it["id"] not in fid[g]:
                        b = bundle(g)
                        before = sum(l.cost for l in b.external._llms.values())
                        try:
                            p = b.predict(it["problem"], text, cand)
                            fid[g].put(it["id"], {"label": p["label"], "decision_score": p["decision_score"],
                                                  "threshold": p["threshold"],
                                                  "cost_usd": sum(l.cost for l in b.external._llms.values()) - before})
                        except (RuntimeError, ValueError):
                            fid[g].put(it["id"], {"label": None, "cost_usd": 0.0})
                    pred = fid[g].get(it["id"])
                    budget.add(pred.get("cost_usd", 0.0))
                    extra += pred.get("cost_usd", 0.0)
                policy = "guarded" if cfg["graded"] == "quotes" else ("graded-edits" if cfg.get("gate") else "trusted-edits")
                st = maths["v4" if cfg.get("math") == "v4" else "single"]
                r = run_tutor(it["problem"], it["reference"], text, initial_extraction=cand,
                              math_verify=lambda p, k, steps: st(p, k, steps, calls), policy=policy,
                              fidelity=CachedFidelity(pred if pred and pred.get("label") else None) if pred else None)
                if any(c.get("api_failures") for c in calls):
                    continue
                if cfg.get("reread") and r["action"] == "CORRECT" and r.get("student_step"):
                    from fidelity_verifier.verifier import numbers
                    a, b2 = r["student_step"]["start"], r["student_step"]["end"]
                    other = texts2.get(it["id"]) or ""
                    if numbers(text[a:b2]) - numbers(other):
                        r = {**r, "action": "CLARIFY"}
                        audit["reread: correction turned into a question"] += 1
                cost = (s or {}).get("cost_usd", 0.0) + extra + sum(c.get("cost_usd") or 0.0 for c in calls)
            stp = r.get("student_step")
            rows[n].put(it["id"], {"id": it["id"], "problem_key": it["problem_key"],
                                   "gold_first_error": t["gold_first_error"], "gold_spans": t["gold_spans"],
                                   "action": r["action"], "student_step": [stp["start"], stp["end"]] if stp else None,
                                   "transcription_error": round(1 - sim(text, it["written"]), 4),
                                   "readings_disagree": bool(numbers_differ(ocr, texts2.get(it["id"]))),
                                   "cost_usd": cost})
    run_pool(work, items, args.workers, budget, f"{split} turns")
    write_json(OUT / f"{split}_audit.json", dict(audit))
    return rows


def numbers_differ(a, b):
    from fidelity_verifier.verifier import numbers
    return bool(a and b and numbers(a) != numbers(b))


def score_split(split):
    d = OUT / split
    res = {}
    by = {}
    for n in CONFIGS:
        p = d / f"{n}.jsonl"
        if p.exists():
            by[n] = JsonlCache(p).data
            m = summarize(list(by[n].values()))
            m["label"] = CONFIGS[n]["label"]
            res[n] = m
    if "single_27b" in by:
        for n in by:
            if n != "single_27b":
                ids = sorted(set(by[n]) & set(by["single_27b"]))
                res[n]["vs_single_27b"] = mcnemar([outcome(by[n][i]) in GOOD for i in ids],
                                                  [outcome(by["single_27b"][i]) in GOOD for i in ids])
    for a, b in (("tidy_ver_ft", "ocr"), ("tidy_ver_ft", "tidy_trust"), ("tidy_ver", "tidy_trust"),
                 ("tidy_ver_ft", "tidy_ver")):
        if a in by and b in by:
            ids = sorted(set(by[a]) & set(by[b]))
            res[a][f"vs_{b}"] = mcnemar([outcome(by[a][i]) in GOOD for i in ids], [outcome(by[b][i]) in GOOD for i in ids])
    if "ocr" in by:                                               # does reading disagreement predict failure?
        rows = list(by["ocr"].values())
        for flag in (True, False):
            part = [r for r in rows if r.get("readings_disagree") == flag]
            if part:
                res.setdefault("_reading", {})[f"readings_disagree={flag}"] = {
                    "n": len(part), "correct_action": round(sum(outcome(r) in GOOD for r in part) / len(part), 4),
                    "mean_transcription_error": round(sum(r["transcription_error"] for r in part) / len(part), 4)}
    write_json(RES / f"{split}_metrics.json", res)
    return res


def select_pipeline():
    m = json.loads((RES / "dev_metrics.json").read_text())
    limit = m.get("single_27b", {}).get("valid_corrected", 10 ** 9)
    ok = [n for n in PIPELINE_CANDIDATES if n in m and m[n]["valid_corrected"] <= limit]
    pick = max(ok or [n for n in PIPELINE_CANDIDATES if n in m],
               key=lambda n: (m[n]["correct_action"], -m[n]["valid_corrected"]))
    out = {"pipeline": pick, "rule": "most correct actions on dev among pipeline configs that tell valid work it is "
           "wrong no more often than the single 27B call", "dev": {n: {k: m[n][k] for k in ("correct_action",
           "valid_corrected", "wrong_corrections", "clarify")} for n in PIPELINE_CANDIDATES if n in m}}
    write_json(RES / "pipeline_selection.json", out)
    print("The pipeline (chosen on dev):", pick)
    return out


def code_hash() -> str:
    files = sorted((ROOT / "experiments").glob("fermat.py")) + sorted((ROOT / "extractor").glob("*.py")) + \
        [ROOT / "math_verifier" / "answer_key_judge.py", ROOT / "experiments" / "single_call.py",
         ROOT / "data" / "fermat.py"]
    return digest([f.read_text() for f in files])


def freeze(selection):
    from data import fermat as D
    plan = {"reader": selection, "pipeline": json.loads((RES / "pipeline_selection.json").read_text())["pipeline"],
            "test_ids": digest(sorted(it["id"] for it in D.load("test"))), "code": code_hash(),
            "bundles": {g: digest((p / "policy.json").read_text()) for g, p in BUNDLES.items() if (p / "policy.json").exists()},
            "hypotheses": [
                "H1: on the test split, the cleaned-up reading gated by the retrained verifier (tidy_ver_ft) takes "
                "more correct actions than grading the raw reading (ocr)",
                "H2: the ungated cleanup (tidy_trust) misses more errors than tidy_ver_ft",
                "H3: the retrained verifier approves unfaithful FERMAT test rewrites less often than the shipped one, "
                "at no worse precision",
                "H4: turns where the two readings disagree on numbers have higher transcription error and fewer correct "
                "actions",
                "H5: the pipeline chosen on dev is within 2 points of, or better than, one 27B call on the reading"],
            "frozen_at": time.strftime("%Y-%m-%d %H:%M")}
    write_json(PLAN, plan)
    print("Plan frozen:", PLAN)
    return plan


def check_frozen(selection):
    if not PLAN.exists():
        sys.exit("No frozen plan: run `python -m experiments.fermat dev` first.")
    from data import fermat as D
    plan = json.loads(PLAN.read_text())
    if plan["code"] != code_hash() or plan["test_ids"] != digest(sorted(it["id"] for it in D.load("test"))):
        sys.exit("The code or the test split changed after the plan was frozen. Re-run `dev` (it is cached) to "
                 "refreeze, or restore the frozen version.")
    return plan


def report():
    def table(res, title):
        L = [f"### {title}", "", "| config | n | correct action | wrong corrections | valid told wrong | clarify | "
             "missed | cost / turn | vs one 27B call |", "|---|---|---|---|---|---|---|---|---|"]
        for n in CONFIGS:
            m = res.get(n)
            if not m or not m.get("n"):
                continue
            vs = m.get("vs_single_27b")
            L.append(f"| {CONFIGS[n]['label']} | {m['n']} | {100 * m['correct_action']:.1f}% | "
                     f"{100 * m['wrong_corrections']:.1f}% | {m['valid_corrected']} | {100 * m['clarify']:.1f}% | "
                     f"{100 * m['missed']:.1f}% | ${m['cost_per_turn_usd']:.5f} | "
                     f"{'' if not vs else '{} v {} ({:.2g})'.format(vs['only_first'], vs['only_second'], vs['p'])} |")
        return "\n".join(L)
    parts = ["# FERMAT: handwritten solutions\n"]
    for name, title in (("reading.json", "Reading"), ("fidelity_data.json", "Automatic fidelity labels"),
                        ("fidelity_fermat_test.json", "Fidelity verifiers on FERMAT test rewrites"),
                        ("pipeline_selection.json", "The pipeline, chosen on dev")):
        if (RES / name).exists():
            parts.append(f"### {title}\n\n```\n{(RES / name).read_text().strip()}\n```\n")
    for split in ("dev", "test"):
        if (RES / f"{split}_metrics.json").exists():
            res = json.loads((RES / f"{split}_metrics.json").read_text())
            parts.append(table(res, f"{split} split") + "\n")
            if "_reading" in res:
                parts.append("Reading disagreement: " + json.dumps(res["_reading"]) + "\n")
    if PLAN.exists():
        parts.append("### Plan frozen before the test run\n\n```\n" + PLAN.read_text().strip() + "\n```\n")
    md = "\n".join(parts)
    (RES / "summary.md").write_text(md)
    print(md)


# ---------------------------------------------------------------------------------------------------- commands

def estimate(args):
    from data import fermat as D
    n = {s: len(D.load(s)) for s in ("fid_train", "dev", "test")}
    est = {"1 reading (dev x2 readers, then all splits)": EST["read"] * (2 * n["dev"] + n["fid_train"] + 2 * n["test"]),
           "2 segment + 3 rewrites (all splits)": (EST["parser"] * 2 + EST["rewrite"] * 2) * sum(n.values()),
           "3 fidelity retraining (judge readings on FERMAT rewrites)": EST["fidelity"] * 1.5 * sum(n.values()),
           "4 pipeline configs (dev + test)": (EST["single"] * 4 + EST["v4"] + EST["fidelity"]) * (n["dev"] + n["test"]),
           "4 Opus on the reading and on the image (test only)": (EST["opus_text"] + EST["opus_image"]) * n["test"]}
    print("Sizes:", n)
    for k, v in est.items():
        print(f"  {k:60s} ${v:6.2f}")
    print(f"  {'total (upper bound)':60s} ${sum(est.values()):6.2f}   ledger ${Budget().spent:.2f} of ${Budget().limit:.0f}")
    return sum(est.values())


def dev(args):
    from data import fermat as D
    hard_env()
    if not os.getenv("OPENROUTER_API_KEY"):
        sys.exit("Set OPENROUTER_API_KEY in .env")
    for m in READERS + [args.parser_model, args.judge_model, args.opus_model]:
        require(m)
    budget = Budget()
    budget.check(estimate(args) * 0.6, "FERMAT phases 1-3 and the dev run", args.force)
    print("\n== 1. reading the dev images with both candidate readers", flush=True)
    dev_items = D.load("dev")
    rc = read_all(dev_items, READERS, budget, args.workers)
    sel = choose_reader(dev_items, rc)
    print("\n== 2. reading fid_train with the chosen reader, segmenting and rewriting fid_train, dev, test", flush=True)
    allitems = D.load("fid_train") + dev_items + D.load("test")
    rc = read_all(D.load("fid_train"), [sel["reader"]], budget, args.workers)
    rc = read_all(D.load("test"), [sel["reader"]], budget, args.workers)
    texts = {it["id"]: reading(it, sel["reader"], rc) for it in allitems}
    seg, rw = segment_and_rewrite(allitems, texts, budget, args.workers, args.parser_model, args.judge_model)
    print("\n== 3. automatic fidelity labels, retraining, and both verifiers on FERMAT test rewrites", flush=True)
    rows, pairs = fidelity_data(allitems, texts, rw, args.parser_model, args.judge_model)
    if not args.skip_retrain:
        train_fidelity()
    score_verifiers(rows, pairs)
    print("\n== 4. every configuration on dev, then the choice of the pipeline", flush=True)
    run_split("dev", args, budget, sel)
    score_split("dev")
    select_pipeline()
    freeze(sel)
    report()
    print(f"\nDev done; ledger ${Budget().spent:.2f}. Next, once: python -m experiments.fermat test")


def test(args):
    hard_env()
    sel = json.loads((OUT / "reader.json").read_text())
    plan = check_frozen(sel)
    budget = Budget()
    run_split("test", args, budget, sel)
    res = score_split("test")
    report()
    print(f"\nTest done; the pipeline (chosen on dev) is {plan['pipeline']}; ledger ${Budget().spent:.2f}.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("plan", "dev", "test", "report", "score"))
    ap.add_argument("--configs", default="all")
    ap.add_argument("--parser-model", default=DEFAULTS["parser"])
    ap.add_argument("--judge-model", default=DEFAULTS["judge"])
    ap.add_argument("--opus-model", default=os.environ.get("TV_OPUS_MODEL", DEFAULTS["opus"]))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--skip-retrain", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        estimate(a)
    elif a.cmd == "report":
        report()
    elif a.cmd == "score":
        for s in ("dev", "test"):
            if (OUT / s).exists():
                score_split(s)
        report()
    else:
        {"dev": dev, "test": test}[a.cmd](a)


if __name__ == "__main__":
    main()
