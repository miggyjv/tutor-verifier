"""Fidelity training, stage 3 (GPU): NLI cross-encoder evidence for every changed span, in both directions.

Zero-shot: the pretrained NLI model's entailment and contradiction probabilities.
Fine-tuned: the same model trained to score a span faithful. Span labels come from extraction labels: every span of
a FAITHFUL extraction is faithful; the single changed span of an UNFAITHFUL extraction is unfaithful; unfaithful
extractions with several changed spans are left out of training (we do not know which span is wrong).

Train and dev are pooled and cross-fitted by problem, so every train/dev span gets a score from a model that never
saw its problem. The number of epochs is chosen on those out-of-fold scores; the final model is trained on all of
train+dev and scores the test spans. Writes <run>/evidence/nli.jsonl and <run>/nli/{zero,ft}.
"""
from __future__ import annotations
import json, math, random, sys, time
from pathlib import Path

from fidelity_verifier import verifier as F
from fidelity_verifier.train.fv4_data import atomic_json


def spans_of(rows):
    out = []
    for r in rows:
        ch = F.changed_steps(F.parse_steps(r["candidate_steps"]))
        for s in ch:
            out.append({"pair_id": r["pair_id"], "step": s["id"], "quote": F.compact(s["source_quote"]),
                        "text": F.compact(s["text"]), "split": r["split"], "problem_id": r["problem_id"],
                        "label": r["label"], "n_changed": len(ch)})
    return out


def span_target(sp):
    if sp["label"] == "FAITHFUL":
        return 1.0
    return 0.0 if sp["n_changed"] == 1 else None


def auroc(y, s):
    pos = [b for a, b in zip(y, s) if a == 1]
    neg = [b for a, b in zip(y, s) if a == 0]
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def train(base, examples, epochs, settings, score_sets=(), seed=224):
    """Fine-tune on [(quote, text, y)] (both orders). Returns {epoch: [scores for each set in score_sets]}."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    torch.manual_seed(seed)
    random.seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForSequenceClassification.from_pretrained(base).to(dev)
    e_id = F.entail_index(model.config)
    pairs = [(q, t, y) for q, t, y in examples] + [(t, q, y) for q, t, y in examples]
    pos = sum(y for _, _, y in pairs) or 1
    pos_weight = torch.tensor((len(pairs) - pos) / pos, device=dev)
    bs, steps_per_epoch = settings["nli_batch"], math.ceil(len(pairs) / settings["nli_batch"])
    opt = torch.optim.AdamW(model.parameters(), lr=settings["nli_lr"], weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps_per_epoch * epochs), steps_per_epoch * epochs)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    scorer = F.NLIScorer.__new__(F.NLIScorer)
    scorer.torch, scorer.device, scorer.max_length, scorer.batch = torch, dev, settings["nli_max_length"], 64
    out = {}
    for epoch in range(1, epochs + 1):
        model.train()
        random.shuffle(pairs)
        for i in range(0, len(pairs), bs):
            chunk = pairs[i:i + bs]
            enc = tok([a for a, _, _ in chunk], [b for _, b, _ in chunk], truncation=True,
                      max_length=settings["nli_max_length"], padding=True, return_tensors="pt").to(dev)
            y = torch.tensor([c[2] for c in chunk], dtype=torch.float32, device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(**enc).logits
            loss = loss_fn(F.binary_margin(torch, logits.float(), e_id), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
        model.eval()
        scorer.models = {"ft": (tok, model, e_id, F.contra_index(model.config))}
        out[epoch] = [[s["nli_ft_faithful"] for s in scorer.score(sset)] if sset else [] for sset in score_sets]
        print(f"    epoch {epoch}: last loss {float(loss):.3f}", flush=True)
    return out, tok, model


def extraction_auc(spans, scores):
    """AUROC of the extraction-level minimum span score against extraction labels."""
    by = {}
    for sp, s in zip(spans, scores):
        lab, low = by.get(sp["pair_id"], (sp["label"], 1.0))
        by[sp["pair_id"]] = (lab, min(low, s))
    y = [1 if lab == "FAITHFUL" else 0 for lab, _ in by.values()]
    return auroc(y, [s for _, s in by.values()])


def main(work: Path):
    settings = json.loads((work / "settings.json").read_text())
    run = Path((work / "run_path.txt").read_text())
    if not settings["use_nli"]:
        print("NLI is off.")
        return
    if (run / "evidence" / "nli_report.json").is_file() and (run / "nli" / "ft" / "config.json").is_file() \
            and not settings.get("force_nli"):
        print("NLI already finished for this run; reusing it. Set FORCE_NLI = True to retrain.")
        return
    import torch
    from sklearn.model_selection import StratifiedGroupKFold
    rows = [json.loads(l) for l in (run / "data" / "rows.jsonl").read_text(encoding="utf-8").splitlines()]
    rows = [r for r in rows if r["edited"] and r["label"] in ("FAITHFUL", "UNFAITHFUL")]
    spans = spans_of(rows)
    base = settings["nli_base"]
    t0 = time.time()
    print(f"{len(spans)} changed spans in {len(rows)} edited extractions. GPU: "
          f"{torch.cuda.get_device_name() if torch.cuda.is_available() else 'none (this will be slow)'}", flush=True)

    # zero-shot ------------------------------------------------------------------------------------------------
    zero_dir = run / "nli" / "zero"
    if not (zero_dir / "config.json").is_file():
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        AutoTokenizer.from_pretrained(base).save_pretrained(zero_dir)
        AutoModelForSequenceClassification.from_pretrained(base).save_pretrained(zero_dir)
    zs = F.NLIScorer(zero_dir, None).score([(s["quote"], s["text"]) for s in spans])
    for sp, z in zip(spans, zs):
        sp.update(z)
    print("Zero-shot scored.", flush=True)

    # cross-fitted fine-tuning on train+dev ----------------------------------------------------------------------
    pool = [s for s in spans if s["split"] in ("train", "dev")]
    test = [s for s in spans if s["split"] == "test"]
    ex_rows = [r for r in rows if r["split"] in ("train", "dev")]
    folds = list(StratifiedGroupKFold(n_splits=settings["nli_folds"], shuffle=True, random_state=224).split(
        ex_rows, [r["label"] for r in ex_rows], [r["problem_id"] for r in ex_rows]))
    oof = {e: [None] * len(pool) for e in range(1, settings["nli_max_epochs"] + 1)}
    index = {id(s): i for i, s in enumerate(pool)}
    for k, (tr, ho) in enumerate(folds, 1):
        tr_ids = {ex_rows[i]["pair_id"] for i in tr}
        ho_ids = {ex_rows[i]["pair_id"] for i in ho}
        examples = [(s["quote"], s["text"], span_target(s)) for s in pool
                    if s["pair_id"] in tr_ids and span_target(s) is not None]
        held = [s for s in pool if s["pair_id"] in ho_ids]
        print(f"  fold {k}/{len(folds)}: {len(examples)} training spans, {len(held)} held out", flush=True)
        scores, _, model = train(base, examples, settings["nli_max_epochs"], settings,
                                 [[(s["quote"], s["text"]) for s in held]])
        for e, (vals,) in scores.items():
            for s, v in zip(held, vals):
                oof[e][index[id(s)]] = v
        del model
        torch.cuda.empty_cache()
    aucs = {e: extraction_auc(pool, v) for e, v in oof.items()}
    best = max(aucs, key=lambda e: (aucs[e], -e))
    print("Out-of-fold extraction AUROC by epoch:", {e: round(a, 4) for e, a in aucs.items()}, "-> epochs =", best)
    for s, v in zip(pool, oof[best]):
        s["nli_ft_faithful"] = v

    # final model on all of train+dev --------------------------------------------------------------------------
    examples = [(s["quote"], s["text"], span_target(s)) for s in pool if span_target(s) is not None]
    scores, tok, model = train(base, examples, best, settings, [[(s["quote"], s["text"]) for s in test]])
    for s, v in zip(test, scores[best][0]):
        s["nli_ft_faithful"] = v
    ft_dir = run / "nli" / "ft"
    model.save_pretrained(ft_dir)
    tok.save_pretrained(ft_dir)
    test_auc = None   # computed in the fit stage, after selection, together with everything else
    (run / "evidence").mkdir(parents=True, exist_ok=True)
    with (run / "evidence" / "nli.jsonl").open("w", encoding="utf-8") as f:
        for s in spans:
            f.write(json.dumps({k: s[k] for k in ("pair_id", "step") + F.NLI_KEYS if k in s}) + "\n")
    atomic_json(run / "evidence" / "nli_report.json", {
        "base": base, "spans": len(spans), "folds": settings["nli_folds"], "oof_auroc_by_epoch": aucs,
        "epochs": best, "training_spans_final": len(examples), "minutes": round((time.time() - t0) / 60, 1),
        "test_auc": test_auc})
    print(f"NLI done in {(time.time() - t0) / 60:.1f} min.")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
