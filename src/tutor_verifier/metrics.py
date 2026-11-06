"""Evaluation metrics (plan section 8). Pure functions over verdicts and labels; no data loading."""
from __future__ import annotations
from collections import Counter, defaultdict
from typing import Iterable, Mapping

Verdict = str  # correct | incorrect | follows_from_error | unresolved
TURN_ERROR = {"incorrect"}


def per_claim_accuracy(pred: Mapping[tuple, Verdict], gold: Mapping[tuple, Verdict]) -> dict:
    keys = sorted(set(pred) & set(gold))
    agree = sum(pred[k] == gold[k] for k in keys)
    conf = Counter((gold[k], pred[k]) for k in keys)
    return {"n": len(keys), "accuracy": agree / len(keys) if keys else None, "confusion": dict(conf)}


def _turn_flags(verdicts: Mapping[tuple, Verdict]) -> dict[str, bool]:
    by_case: dict[str, bool] = defaultdict(bool)
    for (case_id, _), v in verdicts.items():
        by_case[case_id] |= v in TURN_ERROR
    return by_case


def per_turn_detection(pred: Mapping[tuple, Verdict], gold: Mapping[tuple, Verdict]) -> dict:
    p, g = _turn_flags(pred), _turn_flags(gold)
    cases = sorted(set(p) & set(g))
    tp = sum(p[c] and g[c] for c in cases); fp = sum(p[c] and not g[c] for c in cases)
    fn = sum(not p[c] and g[c] for c in cases)
    prec = tp / (tp + fp) if tp + fp else None; rec = tp / (tp + fn) if tp + fn else None
    return {"n": len(cases), "tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec}


def coverage(pred: Mapping[tuple, Verdict]) -> dict:
    n = len(pred); unres = sum(v == "unresolved" for v in pred.values())
    return {"n": n, "formalized": n - unres, "coverage": (n - unres) / n if n else None}


def consistency(groups: Iterable[list[dict[tuple, Verdict]]]) -> dict:
    """groups: for each original turn, a list of verdict maps (original + paraphrases).
    A group agrees if every map has the same turn-level flag AND the same multiset of statuses."""
    n = agree = 0
    for g in groups:
        n += 1
        flags = {any(v in TURN_ERROR for v in m.values()) for m in g}
        bags = {tuple(sorted(Counter(m.values()).items())) for m in g}
        agree += len(flags) == 1 and len(bags) == 1
    return {"n": n, "agree": agree, "rate": agree / n if n else None}


def faithfulness(flip_results: Iterable[bool], control_results: Iterable[bool]) -> dict:
    """flip_results: per flagged synthetic case, did the verdict become correct after the fix?
    control_results: per case, did the flagged verdict stay the same after perturbing an uncited number?"""
    f = list(flip_results); c = list(control_results)
    return {"flip_n": len(f), "flip_rate": sum(f) / len(f) if f else None,
            "control_n": len(c), "control_rate": sum(c) / len(c) if c else None}


def abstention(pred: Mapping[tuple, Verdict], gold: Mapping[tuple, Verdict]) -> dict:
    """On the human hard set: of claims gold says are unresolved (garbled), how many did we abstain on,
    and how many did we answer confidently (any status but unresolved)?"""
    keys = [k for k in gold if gold[k] == "unresolved" and k in pred]
    abst = sum(pred[k] == "unresolved" for k in keys)
    return {"garbled_n": len(keys), "abstained": abst, "confident": len(keys) - abst,
            "abstain_rate": abst / len(keys) if keys else None}


def per_model(verdicts_by_case: Mapping[str, Mapping[tuple, Verdict]], model_of: Mapping[str, str]) -> dict:
    out: dict[str, Counter] = defaultdict(Counter)
    for case_id, vs in verdicts_by_case.items():
        m = model_of[case_id]
        out[m]["turns"] += 1
        out[m]["turns_with_error"] += any(v in TURN_ERROR for v in vs.values())
        for v in vs.values():
            out[m][v] += 1
    return {m: dict(c) for m, c in sorted(out.items())}
