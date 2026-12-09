"""Fidelity training, stage 4: rules, combiners, operating points, held-out evaluation, error analysis, and the exported bundle.

Protocol (everything before "test" is decided without looking at test labels):
  - Rules: each deterministic rule is switched on only if, on train+dev edited extractions, it fires at least
    RULE_MIN_FIRES times and at least RULE_MIN_PRECISION of those are UNFAITHFUL. A rule that fires rejects.
  - Combiners: for each evidence set, a logistic regression and a gradient-boosted tree model are compared by
    5-fold problem-grouped cross-validation over train+dev (out-of-fold average precision for FAITHFUL).
  - Deployed evidence set: highest out-of-fold average precision (ties: fewer model calls).
  - Thresholds from out-of-fold scores: "precision" = lowest score whose approvals reach TARGET_PRECISION;
    "recall" = the score that reaches two-thirds recall on faithful edits (the old notebooks' target);
    reject threshold = at most 10% of faithful edits fall below it.
  - Final combiners are refit on all of train+dev; then test is scored once.
"""
from __future__ import annotations
import json, math, random, shutil, sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from fidelity_verifier import verifier as F
from fidelity_verifier.train.fv4_data import atomic_json, write_csv

CALL_COST = {"deterministic": 0, "code": 1, "nli": 0, "judge": 3}   # model calls per edited extraction


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()] if path.exists() else []


def build(run: Path, settings: dict):
    rows = load_jsonl(run / "data" / "rows.jsonl")
    llm = {o["pair_id"]: o for o in load_jsonl(run / "evidence" / "llm.jsonl")}
    nli = defaultdict(dict)
    for o in load_jsonl(run / "evidence" / "nli.jsonl"):
        nli[o["pair_id"]][o["step"]] = o
    edited = [r for r in rows if r["edited"] and r["label"] in ("FAITHFUL", "UNFAITHFUL")]
    for r in edited:
        steps = F.parse_steps(r["candidate_steps"])
        e = llm.get(r["pair_id"], {})
        feats, spans = F.extraction_features(r["problem"], r["student"], steps, e.get("judge"), e.get("trans"),
                                             nli.get(r["pair_id"]))
        r["features"], r["spans"] = feats, spans
        r["y"] = int(r["label"] == "FAITHFUL")
        cats = [F.diff_category(sp) for sp in spans]
        order = ["number changed or removed", "operation changed", "number added", "negation changed",
                 "text deleted, nothing added", "scope or quantity word changed", "rewording, numbers intact"]
        r["diff_category"] = min(cats, key=order.index) if cats else ""
        r["mechanism_category"] = F.mechanism_category(r["mechanism"])
    return rows, edited


def rules_report(pool, settings):
    out, enabled = {}, []
    for rule in F.RULES:
        fired = [r for r in pool if any(sp.get(rule) for sp in r["spans"])]
        bad = sum(r["y"] == 0 for r in fired)
        prec = bad / len(fired) if fired else None
        on = len(fired) >= settings["rule_min_fires"] and prec is not None and prec >= settings["rule_min_precision"]
        out[rule] = {"fires_on_train_dev": len(fired), "unfaithful_among_fired": bad,
                     "precision_unfaithful": None if prec is None else round(prec, 4),
                     "faithful_edits_it_would_reject": len(fired) - bad, "enabled": on}
        if on:
            enabled.append(rule)
    return out, enabled


def make_models(seed):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return {
        "logistic": lambda: make_pipeline(SimpleImputer(strategy="median", add_indicator=True,
                                                        keep_empty_features=True),
                                          StandardScaler(), LogisticRegression(C=0.5, class_weight="balanced",
                                                                               max_iter=5000)),
        "boosted_trees": lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=250,
                                                                l2_regularization=1.0, class_weight="balanced",
                                                                random_state=seed),
    }


def average_precision(y, s):
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, s)) if 0 < sum(y) < len(y) else float("nan")


def roc_auc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if 0 < sum(y) < len(y) else float("nan")


def at(y, s, t):
    y, s = np.asarray(y), np.asarray(s)
    a = s >= t
    tp, fp = int((a & (y == 1)).sum()), int((a & (y == 0)).sum())
    P, N = int((y == 1).sum()), int((y == 0).sum())
    fn, tn = P - tp, N - fp
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / P if P else float("nan")
    f1f = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    f1u = 2 * tn / (2 * tn + fn + fp) if tn else 0.0
    return {"approved": tp + fp, "faithful_approved": tp, "faithful_total": P, "unfaithful_approved": fp,
            "unfaithful_total": N, "faithful_recall": rec, "false_approval_rate": fp / N if N else float("nan"),
            "faithful_precision": prec, "macro_f1": (f1f + f1u) / 2}


def thresholds(y, s, settings):
    y, s = np.asarray(y), np.asarray(s)
    cands = sorted(set(s.tolist()), reverse=True)
    prec_t, best_prec = None, (-1, None)
    for t in cands:                                     # descending: the first time the target is met from below
        m = at(y, s, t)
        if m["approved"] >= settings["min_approvals"]:
            if m["faithful_precision"] >= settings["target_precision"]:
                prec_t = t                              # keep lowering while the target still holds
            if m["faithful_precision"] > best_prec[0]:
                best_prec = (m["faithful_precision"], t)
    reached = prec_t is not None
    if not reached:
        prec_t = best_prec[1] if best_prec[1] is not None else float("inf")
    rec_t = next((t for t in cands if at(y, s, t)["faithful_recall"] >= settings["target_recall"]), cands[-1])
    faithful = np.sort(s[y == 1])
    rej_t = float(faithful[int(math.floor(0.10 * len(faithful)))]) if len(faithful) else 0.0
    return {"precision": float(prec_t), "precision_target_reached": reached, "recall": float(rec_t),
            "reject": rej_t}


def cv_scores(pool, cols, enabled, settings, kind):
    from sklearn.model_selection import StratifiedGroupKFold
    x = F.matrix([r["features"] for r in pool], cols)
    y = np.array([r["y"] for r in pool])
    g = [r["problem_id"] for r in pool]
    rejected = np.array([bool(F.fired_rules(r["spans"], enabled)) for r in pool])
    oof = np.zeros(len(pool))
    for tr, ho in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=settings["seed"]).split(x, y, g):
        tr = tr[~rejected[tr]]
        model = make_models(settings["seed"])[kind]()
        model.fit(x[tr], y[tr])
        oof[ho] = model.predict_proba(x[ho])[:, 1]
    oof[rejected] = 0.0
    return oof, rejected


def evidence_sets(settings):
    groups = ["deterministic"] + [g for g, on in (("code", settings["use_code"]), ("judge", settings["use_judge"]),
                                                  ("nli", settings["use_nli"])) if on]
    sets = {"deterministic only": ["deterministic"]}
    for g in groups[1:]:
        sets[f"{g} only"] = [g]
        sets[f"deterministic + {g}"] = ["deterministic", g]
    if len(groups) > 2:
        sets["all evidence"] = groups
    return sets


def bootstrap(test, scores, t, other=None, other_t=None, draws=2000, seed=224):
    """95% intervals resampling whole problems. With other, also the paired difference (this - other)."""
    by = defaultdict(list)
    for i, r in enumerate(test):
        by[r["problem_id"]].append(i)
    keys = sorted(by)
    rng = random.Random(seed)
    y = np.array([r["y"] for r in test])
    vals = defaultdict(list)
    for _ in range(draws):
        idx = [i for k in (rng.choice(keys) for _ in keys) for i in by[k]]
        m = at(y[idx], np.asarray(scores)[idx], t)
        for k in ("faithful_recall", "false_approval_rate", "faithful_precision"):
            vals[k].append(m[k])
        if other is not None:
            o = at(y[idx], np.asarray(other)[idx], other_t)
            for k in ("faithful_recall", "false_approval_rate", "faithful_precision"):
                vals["delta_" + k].append(m[k] - o[k])
    out = {}
    for k, v in vals.items():
        v = sorted(x for x in v if not math.isnan(x))
        out[k] = [round(v[int(0.025 * len(v))], 4), round(v[int(0.975 * len(v)) - 1], 4)] if v else None
    return out


def clean(obj):
    if isinstance(obj, float):
        return None if math.isnan(obj) or math.isinf(obj) else round(obj, 6)
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        return clean(float(obj))
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return obj



# ---------------------------------------------------------------------------------------------------- variant search
# Added after run b66a1f7e3a36be94, where the logistic combiner approved 33 test rewrites that all three readings
# called DIFFERENT, and the cumulative threshold admitted a band of approvals that were only about 45% faithful.
# Within the chosen evidence set, twelve variants are compared on out-of-fold train+dev and the best F0.5 wins:
#   combiner   logistic | logistic with sign constraints on the judge features | boosted trees, monotone in them
#   threshold  cumulative (approvals >= target faithful overall) | marginal (isotonic P(faithful) >= target)
#   veto       off | on (never approve when every reading called a step DIFFERENT)

JUDGE_DOWN = ["max_diff_share", "mean_diff_share"] + [f"max_type_{t}" for t in F.JTYPES + ("other",)]
JUDGE_UP = ["judge_unanimous_same"]
VARIANT_COMBINERS = ("logistic", "logistic, sign-constrained", "boosted trees, monotone")


def signs(cols):
    return [(-1 if c in JUDGE_DOWN else 1 if c in JUDGE_UP else 0) for c in cols]


def fit_signed_logistic(x, y, cols, C=0.5):
    """Logistic regression whose judge DIFFERENT coefficients are <= 0 (and 'unanimous SAME' >= 0), with the same
    loss, L2 and class weights as the plain one. Returns a plain sklearn Pipeline so the bundle loads anywhere."""
    from scipy.optimize import minimize
    from sklearn.pipeline import make_pipeline
    pipe = make_models(224)["logistic"]()
    prep = make_pipeline(*[st for _, st in pipe.steps[:2]])
    z = prep.fit_transform(x)
    sg = signs(cols) + [0] * (z.shape[1] - len(cols))
    bounds = [(None, 0) if v < 0 else (0, None) if v > 0 else (None, None) for v in sg] + [(None, None)]
    w_cls = {k: len(y) / (2 * (y == k).sum()) for k in (0, 1)}
    sw = np.array([w_cls[v] for v in y])

    def loss(theta):
        w, b = theta[:-1], theta[-1]
        m = z @ w + b
        p = 1 / (1 + np.exp(-m))
        g = sw * (p - y)
        return 0.5 * w @ w + C * np.sum(sw * (np.logaddexp(0, m) - y * m)), np.append(w + C * (z.T @ g), C * g.sum())

    res = minimize(loss, np.zeros(z.shape[1] + 1), jac=True, method="L-BFGS-B", bounds=bounds,
                   options={"maxiter": 5000})
    lr = pipe.steps[2][1]
    lr.coef_, lr.intercept_, lr.classes_ = res.x[None, :-1], res.x[-1:], np.array([0, 1])
    lr.n_features_in_, lr.n_iter_ = z.shape[1], np.array([res.nit])
    return pipe


def fit_variant(kind, x, y, cols, seed):
    from sklearn.ensemble import HistGradientBoostingClassifier
    if kind == "logistic":
        return make_models(seed)["logistic"]().fit(x, y)
    if kind == "logistic, sign-constrained":
        return fit_signed_logistic(x, y, cols)
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=250, l2_regularization=1.0,
                                          class_weight="balanced", random_state=seed,
                                          monotonic_cst=signs(cols)).fit(x, y)


def marginal_threshold(y, s, target):
    from sklearn.isotonic import IsotonicRegression
    iso = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(s, y)
    ok = [t for t in sorted(set(np.asarray(s).tolist())) if iso.predict([t])[0] >= target]
    return float(min(ok)) if ok else float("inf")


def cumulative_threshold(y, s, target, min_approvals):
    y, s, best = np.asarray(y), np.asarray(s), None
    for t in sorted(set(s.tolist()), reverse=True):
        a = s >= t
        if a.sum() >= min_approvals and y[a].mean() >= target:
            best = t
    return float(best) if best is not None else float("inf")


def f05(y, a):
    y, a = np.asarray(y), np.asarray(a)
    tp, fp = int((a & (y == 1)).sum()), int((a & (y == 0)).sum())
    if not tp:
        return 0.0
    p, r = tp / (tp + fp), tp / int((y == 1).sum())
    return 1.25 * p * r / (0.25 * p + r)


def unanimous(part):
    return np.array([r["features"].get("max_diff_share") == 1.0 for r in part])


def search_variants(pool, test, cols, enabled, settings):
    from sklearn.model_selection import StratifiedGroupKFold
    x, y = F.matrix([r["features"] for r in pool], cols), np.array([r["y"] for r in pool])
    rej = np.array([bool(F.fired_rules(r["spans"], enabled)) for r in pool])
    keep = ~rej
    xt = F.matrix([r["features"] for r in test], cols)
    rej_t = np.array([bool(F.fired_rules(r["spans"], enabled)) for r in test])
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=settings["seed"]).split(
        x, y, [r["problem_id"] for r in pool]))
    un, un_t, out = unanimous(pool), unanimous(test), []
    for kind in VARIANT_COMBINERS:
        oof = np.zeros(len(pool))
        for tr, ho in folds:
            tr = tr[keep[tr]]
            oof[ho] = fit_variant(kind, x[tr], y[tr], cols, settings["seed"]).predict_proba(x[ho])[:, 1]
        oof[rej] = 0.0
        final = fit_variant(kind, x[keep], y[keep], cols, settings["seed"])
        s_test = final.predict_proba(xt)[:, 1]
        s_test[rej_t] = 0.0
        for rule, t in (("cumulative", cumulative_threshold(y, oof, settings["target_precision"], settings["min_approvals"])),
                        ("marginal", marginal_threshold(y, oof, settings["target_precision"]))):
            for veto in (False, True):
                a = (oof >= t) & ~(veto & un)
                out.append({"combiner": kind, "threshold_rule": rule, "veto": veto, "threshold": t,
                            "oof_f05": f05(y, a), "oof": at(y, np.where(veto & un, -1.0, oof), t),
                            "model": final, "oof_scores": oof, "s_test": s_test})
    best = max(out, key=lambda v: (round(v["oof_f05"], 4), not v["veto"], v["combiner"] == "logistic"))
    for v in out:
        v["test"] = at([r["y"] for r in test], np.where(v["veto"] & un_t, -1.0, v["s_test"]), v["threshold"])
    return out, best


def main(work: Path):
    import joblib
    settings = json.loads((work / "settings.json").read_text())
    run = Path((work / "run_path.txt").read_text())
    rows, edited = build(run, settings)
    pool = [r for r in edited if r["split"] in ("train", "dev")]
    test = [r for r in edited if r["split"] == "test"]
    print(f"Edited extractions: {len(pool)} train+dev, {len(test)} test "
          f"({sum(r['y'] for r in test)} faithful, {sum(1 - r['y'] for r in test)} unfaithful)", flush=True)

    # 4. rules ---------------------------------------------------------------------------------------------------
    rules, enabled = rules_report(pool, settings)
    atomic_json(run / "rules_report.json", {"min_fires": settings["rule_min_fires"],
                                            "min_precision": settings["rule_min_precision"], "rules": rules,
                                            "enabled": enabled})
    print("Rules enabled:", enabled or "none", flush=True)

    # 2/3/5. combiners per evidence set, cross-validated on train+dev ------------------------------------------
    y_pool, y_test = [r["y"] for r in pool], [r["y"] for r in test]
    results, finals = {}, {}
    for name, groups in evidence_sets(settings).items():
        cols = [c for g in groups for c in F.FEATURE_GROUPS[g]]
        best = None
        for kind in make_models(settings["seed"]):
            oof, rejected = cv_scores(pool, cols, enabled, settings, kind)
            ap = average_precision(y_pool, oof)
            if best is None or ap > best[1]:
                best = (kind, ap, oof, rejected)
        kind, ap, oof, rejected = best
        th = thresholds(y_pool, oof, settings)
        keep = [r for r, rej in zip(pool, rejected) if not rej]
        model = make_models(settings["seed"])[kind]()
        model.fit(F.matrix([r["features"] for r in keep], cols), np.array([r["y"] for r in keep]))
        s_test = model.predict_proba(F.matrix([r["features"] for r in test], cols))[:, 1]
        s_test[[bool(F.fired_rules(r["spans"], enabled)) for r in test]] = 0.0
        results[name] = {"groups": groups, "model": kind, "oof_average_precision": ap,
                         "oof_auroc": roc_auc(y_pool, oof), "thresholds": th,
                         "oof_at_precision_policy": at(y_pool, oof, th["precision"]),
                         "oof_at_recall_policy": at(y_pool, oof, th["recall"]),
                         "test_average_precision": average_precision(y_test, s_test),
                         "test_auroc": roc_auc(y_test, s_test),
                         "test_at_precision_policy": at(y_test, s_test, th["precision"]),
                         "test_at_recall_policy": at(y_test, s_test, th["recall"]),
                         "llm_calls_per_edit": sum(CALL_COST[g] for g in groups)}
        finals[name] = (model, cols, oof, s_test, th)
        print(f"  {name:32s} {kind:13s} OOF AP {ap:.3f} | test: recall-policy "
              f"{results[name]['test_at_recall_policy']['faithful_approved']}/{results[name]['test_at_recall_policy']['faithful_total']}"
              f" faithful, {results[name]['test_at_recall_policy']['unfaithful_approved']}/"
              f"{results[name]['test_at_recall_policy']['unfaithful_total']} unfaithful approved", flush=True)

    chosen = max(results, key=lambda n: (round(results[n]["oof_average_precision"], 3),
                                         -results[n]["llm_calls_per_edit"]))
    model, cols, oof, s_test, th = finals[chosen]
    s_test_evidence = s_test                       # the evidence-set model, for the two-thirds-recall row
    combiner_name, veto, variants = results[chosen]["model"], False, None
    if settings.get("variant_search", True):
        variants, best = search_variants(pool, test, cols, enabled, settings)
        model, oof, s_test = best["model"], best["oof_scores"], best["s_test"]
        combiner_name, pol_name, approve_t, veto = best["combiner"], best["threshold_rule"], best["threshold"], best["veto"]
        write_csv(run / "variants.csv", [{"combiner": v["combiner"], "threshold": v["threshold_rule"],
                                          "veto": v["veto"], "t": round(v["threshold"], 4),
                                          "oof_f05": round(v["oof_f05"], 4),
                                          "oof_faithful": f"{v['oof']['faithful_approved']}/{v['oof']['faithful_total']}",
                                          "oof_unfaithful": f"{v['oof']['unfaithful_approved']}/{v['oof']['unfaithful_total']}",
                                          "test_faithful": f"{v['test']['faithful_approved']}/{v['test']['faithful_total']}",
                                          "test_unfaithful": f"{v['test']['unfaithful_approved']}/{v['test']['unfaithful_total']}",
                                          "chosen": v is best} for v in variants],
                  ["combiner", "threshold", "veto", "t", "oof_f05", "oof_faithful", "oof_unfaithful", "test_faithful",
                   "test_unfaithful", "chosen"])
    else:
        pol_name = settings["deploy_policy"]
        approve_t = th[pol_name]
    faithful_oof = np.sort(np.asarray(oof)[np.asarray(y_pool) == 1])
    reject_t = min(float(faithful_oof[int(0.10 * len(faithful_oof))]) if len(faithful_oof) else 0.0, approve_t)
    # a vetoed rewrite is labeled UNFAITHFUL by the bundle; for counting, give it a score below every threshold
    s_raw_test = s_test
    s_test = np.where(veto & unanimous(test), -1.0, s_test)
    oof = np.where(veto & unanimous(pool), -1.0, oof)
    print(f"Deployed: {chosen} ({combiner_name}), {pol_name} threshold, approve >= {approve_t:.4f}, "
          f"reject < {reject_t:.4f}, veto {'on' if veto else 'off'}", flush=True)

    # incumbent -------------------------------------------------------------------------------------------------
    inc = {}
    p = run / "incumbent_test_predictions.csv"
    if p.exists():
        import csv
        with p.open(encoding="utf-8") as f:
            inc = {r["pair_id"]: r for r in csv.DictReader(f)}
    have_inc = bool(inc) and all(r["pair_id"] in inc for r in test)
    inc_approve = np.array([1.0 if have_inc and inc[r["pair_id"]]["label"] == "FAITHFUL" else 0.0 for r in test])

    # test evaluation -------------------------------------------------------------------------------------------
    three = [F.decide(float(s), {"approve_threshold": approve_t, "reject_threshold": reject_t}) for s in s_test]
    test_metrics = {
        "test_edited": len(test), "faithful": sum(y_test), "unfaithful": len(test) - sum(y_test),
        "problems": len({r["problem_id"] for r in test}), "deployed_evidence": chosen,
        "deployed_model": combiner_name, "deployed_policy": pol_name, "judge_veto": veto,
        "approve_threshold": approve_t, "reject_threshold": reject_t,
        "precision_target": settings["target_precision"],
        "precision_target_reached_on_train_dev": bool(np.isfinite(approve_t)),
        "deployed": at(y_test, s_test, approve_t),
        "deployed_bootstrap_95": bootstrap(test, s_test, approve_t, inc_approve if have_inc else None, 0.5),
        "recall_policy": at(y_test, s_test_evidence, th["recall"]),
        "recall_policy_bootstrap_95": bootstrap(test, s_test_evidence, th["recall"], inc_approve if have_inc else None, 0.5),
        "three_way": {lab: {"faithful": sum(1 for t, r in zip(three, test) if t == lab and r["y"]),
                            "unfaithful": sum(1 for t, r in zip(three, test) if t == lab and not r["y"])}
                      for lab in F.LABELS},
        "test_average_precision": average_precision(y_test, s_raw_test),
        "test_auroc": roc_auc(y_test, s_raw_test),
        "incumbent": at(y_test, inc_approve, 0.5) if have_inc else None,
        # per data source (grade-school annotation set, FERMAT), so a mixed test set can be read separately
        "by_source": {src: at([r["y"] for r, _ in grp], np.array([sc for _, sc in grp]), approve_t)
                      for src in sorted({r["source"] or "(none)" for r in test})
                      for grp in [[(r, sc) for r, sc in zip(test, s_test) if (r["source"] or "(none)") == src]]},
        "note": "The test problems were inspected in earlier rounds of this project; treat as follow-up evidence.",
    }
    atomic_json(run / "test_metrics.json", clean(test_metrics))
    atomic_json(run / "ablations.json", clean(results))
    write_csv(run / "ablations.csv", [{"evidence": n, "model": v["model"], "llm_calls_per_edit": v["llm_calls_per_edit"],
                                       "oof_average_precision": round(v["oof_average_precision"], 4),
                                       "test_average_precision": round(v["test_average_precision"], 4),
                                       **{f"recall_policy_{k}": v["test_at_recall_policy"][k] for k in
                                          ("faithful_approved", "unfaithful_approved", "faithful_precision", "macro_f1")},
                                       **{f"precision_policy_{k}": v["test_at_precision_policy"][k] for k in
                                          ("faithful_approved", "unfaithful_approved", "faithful_precision", "macro_f1")}}
                                      for n, v in results.items()],
              ["evidence", "model", "llm_calls_per_edit", "oof_average_precision", "test_average_precision"]
              + [f"recall_policy_{k}" for k in ("faithful_approved", "unfaithful_approved", "faithful_precision", "macro_f1")]
              + [f"precision_policy_{k}" for k in ("faithful_approved", "unfaithful_approved", "faithful_precision", "macro_f1")])

    # 1. error analysis -----------------------------------------------------------------------------------------
    def table(part, approved_new, approved_inc):
        out = {}
        for field in ("diff_category", "mechanism_category", "kind", "source"):
            t = defaultdict(Counter)
            for r, an, ai in zip(part, approved_new, approved_inc):
                c = t[r[field] or "(none)"]
                c["edits"] += 1
                c["faithful"] += r["y"]
                c["new_false_approvals"] += int(an and not r["y"])
                c["new_false_rejections"] += int((not an) and r["y"])
                if have_inc:
                    c["incumbent_false_approvals"] += int(ai and not r["y"])
                    c["incumbent_false_rejections"] += int((not ai) and r["y"])
            out[field] = {k: dict(v) for k, v in sorted(t.items(), key=lambda kv: -kv[1]["edits"])}
        return out
    new_ok = [bool(s >= approve_t) for s in s_test]
    analysis = {"test": table(test, new_ok, [bool(a) for a in inc_approve]),
                "train_dev_out_of_fold": table(pool, [bool(s >= approve_t) for s in oof], [False] * len(pool)),
                "note": ("diff_category comes from the deterministic comparison of the riskiest changed step; "
                         "mechanism_category is a keyword reading of the generator's stated mechanism, when "
                         "available. Incumbent columns are test only.")}
    atomic_json(run / "error_analysis.json", analysis)

    def row_out(r, s, lab, approved, split):
        risky = F.risky_step(r["spans"])
        sp = next((x for x in r["spans"] if x["id"] == risky), {})
        steps = {x["id"]: x for x in F.parse_steps(r["candidate_steps"])}
        return {"pair_id": r["pair_id"], "problem_id": r["problem_id"], "split": split, "gold": r["label"],
                "score": round(float(s), 6), "label": lab, "approved": int(approved),
                "incumbent_label": inc.get(r["pair_id"], {}).get("label", "") if split == "test" else "",
                "incumbent_score": inc.get(r["pair_id"], {}).get("decision_score", "") if split == "test" else "",
                "rules_fired": ";".join(F.fired_rules(r["spans"], enabled)), "n_changed": r["n_changed"],
                "risky_step": risky, "diff_category": r["diff_category"],
                "mechanism_category": r["mechanism_category"], "mechanism": r["mechanism"],
                "judge_diff_share": sp.get("diff_share"), "code_repair": sp.get("code_repair"),
                "nli_ft_faithful": sp.get("nli_ft_faithful"),
                "student_wrote": F.compact(steps.get(risky, {}).get("source_quote", "")),
                "extraction_says": F.compact(steps.get(risky, {}).get("text", "")), "kind": r["kind"],
                "source": r["source"]}
    fields = list(row_out(test[0], 0, "", 0, "test").keys()) if test else []
    preds = [row_out(r, s, lab, s >= approve_t, "test") for r, s, lab in zip(test, s_test, three)]
    write_csv(run / "test_predictions.csv", preds, fields)
    write_csv(run / "oof_predictions_train_dev.csv",
              [row_out(r, s, F.decide(float(s), {"approve_threshold": approve_t, "reject_threshold": reject_t}),
                       s >= approve_t, r["split"]) for r, s in zip(pool, oof)], fields)
    fa = [p for p in preds if p["gold"] == "UNFAITHFUL" and (p["approved"] or p["incumbent_label"] == "FAITHFUL")]
    write_csv(run / "false_approvals_test.csv", fa, fields)

    # export bundle ---------------------------------------------------------------------------------------------
    groups = results[chosen]["groups"]
    bundle = run / "verifier_bundle"
    if bundle.exists():
        shutil.rmtree(bundle)
    bundle.mkdir(parents=True)
    shutil.copy(Path(F.__file__), bundle / "fidelity_verifier.py")
    joblib.dump(model, bundle / "combiner.joblib")
    uses_nli = "nli" in groups
    if uses_nli:
        shutil.copytree(run / "nli" / "zero", bundle / "nli_zero")
        shutil.copytree(run / "nli" / "ft", bundle / "nli_ft")
    backend = settings["llm_backend"]
    role = lambda r: {"backend": backend, "model": settings[f"{r}_model"] if backend == "openrouter"
                      else settings["vllm_model"], "openrouter_model": settings[f"{r}_model"]}
    policy = {"version": F.VERSION, "evidence": chosen, "groups": groups, "combiner": combiner_name,
              "judge_veto": veto,
              "features": cols, "enabled_rules": enabled, "approve_threshold": approve_t,
              "reject_threshold": reject_t, "policy": pol_name, "target_precision": settings["target_precision"],
              "uses_judge": "judge" in groups, "uses_code": "code" in groups, "uses_nli": uses_nli,
              "judge_readings": settings["judge_readings"], "judge": role("judge"), "translator": role("translator"),
              "vllm_kwargs": settings.get("vllm_kwargs"), "run_signature": run.name,
              "test_summary": clean(test_metrics["deployed"])}
    atomic_json(bundle / "policy.json", clean(policy))
    import sklearn
    reqs = [f"scikit-learn=={sklearn.__version__}", f"numpy=={np.__version__}", "joblib", "httpx"]
    if uses_nli:
        import torch, transformers
        reqs += [f"transformers=={transformers.__version__}", "torch", "sentencepiece", "protobuf"]
    if backend == "vllm":
        reqs.append("vllm  # only for the local judge; see README")
    (bundle / "requirements.txt").write_text("\n".join(reqs) + "\n")
    (bundle / "README.md").write_text(bundle_readme(policy, test_metrics), encoding="utf-8")

    # round trip: the exported bundle must reproduce the scores computed here ----------------------------------
    import os
    os.environ["TV_FIDELITY_CACHE_DIR"] = str(Path(settings["runs_dir"]) / "llm_cache")
    sys.path.insert(0, str(bundle))
    import importlib.util
    spec = importlib.util.spec_from_file_location("_fv4_bundle", bundle / "fidelity_verifier.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    loaded = mod.FidelityVerifier.load(bundle)
    checks, label_mismatch = [], 0
    for r, s, s_eff in list(zip(test, s_raw_test, s_test))[: settings["roundtrip_rows"]]:
        got = loaded.predict(r["problem"], r["student"], r["candidate_steps"])
        checks.append(abs(got["decision_score"] - float(s)))
        label_mismatch += (got["label"] == "FAITHFUL") != bool(s_eff >= approve_t)
    shutil.rmtree(bundle / "__pycache__", ignore_errors=True)
    rt = {"rows": len(checks), "max_abs_difference": max(checks) if checks else None,
          "approval_mismatches": label_mismatch}
    atomic_json(run / "roundtrip_check.json", rt)
    print("Round trip:", rt, flush=True)
    if (checks and max(checks) > 1e-3) or label_mismatch:
        print("WARNING: the exported bundle does not reproduce the stage scores. Check the NLI batch settings.")

    summary = summary_md(run, settings, rules, enabled, results, chosen, test_metrics, analysis, have_inc)
    (run / "summary.md").write_text(summary, encoding="utf-8")
    atomic_json(run / "COMPLETE.json", {"run": str(run), "bundle": str(bundle), "deployed": chosen})
    print(summary)


def pct(x):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.1f}%"


def bundle_readme(policy, tm):
    d = tm["deployed"]
    return f"""# Fidelity verifier v4

Load it the way the tutor loads every fidelity bundle:

```python
import sys; sys.path.insert(0, "artifacts/fidelity")
from fidelity_verifier import FidelityVerifier
v = FidelityVerifier.load("artifacts/fidelity")
v.predict(problem, student, {{"steps": [{{"id": "S1", "text": "...", "source_quote": "..."}}]}})
```

`predict` returns `label` (FAITHFUL / AMBIGUOUS / UNFAITHFUL), `decision_score` (P(faithful) from the combiner),
`threshold` (the approve threshold), `reject_threshold`, `risky_step`, `reasons` and per-span evidence.
The controller accepts a rewrite only on FAITHFUL; anything else falls back to the student's quoted spans.

Evidence used: **{policy['evidence']}** ({policy['combiner']}). Rules that reject outright:
{', '.join(policy['enabled_rules']) or 'none'}.
Model calls per edited extraction: {policy['judge_readings'] if policy['uses_judge'] else 0} difference-finder
readings{' + 1 translation' if policy['uses_code'] else ''}.
Judge backend: `{policy['judge']['backend']}` / `{policy['judge']['model']}`.
{'Set OPENROUTER_API_KEY. Without a judge, predict raises RuntimeError and the controller treats the rewrite as not accepted.' if policy['judge']['backend'] == 'openrouter' else 'The judge ran on vLLM on a GPU. On a machine without that model, set TV_FIDELITY_BACKEND=openrouter to use ' + policy['judge']['openrouter_model'] + ' instead; scores then come from a different judge than the one the combiner was trained on.'}

Held-out test (edited extractions): {d['faithful_approved']}/{d['faithful_total']} faithful rewrites approved
({pct(d['faithful_recall'])}), {d['unfaithful_approved']}/{d['unfaithful_total']} unfaithful approved
({pct(d['false_approval_rate'])}), precision of approvals {pct(d['faithful_precision'])}.
"""


def summary_md(run, settings, rules, enabled, results, chosen, tm, analysis, have_inc):
    audit = json.loads((run / "data_audit.json").read_text())
    lab = audit["labels"]
    L = [f"# Fidelity verifier v4: run {run.name}", "",
         f"Test: {tm['test_edited']} edited extractions on {tm['problems']} problems "
         f"({tm['faithful']} faithful, {tm['unfaithful']} unfaithful).", "",
         "## 1. Labels", "",
         f"- Rows with two reviewer labels: {lab['rows_with_two_reviewer_labels']}; raw agreement "
         f"{pct(lab['raw_agreement'])}; Cohen's kappa {lab['cohen_kappa']}. On edited rows: kappa "
         f"{lab['edited_cohen_kappa']}.",
         f"- Rows with a final label but no reviewer label: {lab['rows_with_no_reviewer_label']} "
         f"(of those, equal to the AI suggestion: {lab['of_those_label_equals_ai_label']}).",
         f"- Verbatim rows labeled not faithful: {lab['verbatim_rows_labeled_not_faithful']}.", "",
         "## 4. Rules (decided on train+dev)", "", "| rule | fires | unfaithful | precision | enabled |",
         "|---|---|---|---|---|"]
    for k, v in rules.items():
        L.append(f"| {k} | {v['fires_on_train_dev']} | {v['unfaithful_among_fired']} | "
                 f"{pct(v['precision_unfaithful'])} | {'yes' if v['enabled'] else 'no'} |")
    L += ["", "## 2, 3, 5. Evidence sets (test, edited extractions)", "",
          "Enabled rules reject in every row of this table; the evidence set is what the combiner sees.", "",
          "| evidence | model | calls | OOF AP | test AP | recall policy: faithful / unfaithful approved | "
          "precision policy: faithful / unfaithful approved |", "|---|---|---|---|---|---|---|"]
    for n, v in results.items():
        a, b = v["test_at_recall_policy"], v["test_at_precision_policy"]
        L.append(f"| {n}{' **(deployed)**' if n == chosen else ''} | {v['model']} | {v['llm_calls_per_edit']} | "
                 f"{v['oof_average_precision']:.3f} | {v['test_average_precision']:.3f} | "
                 f"{a['faithful_approved']}/{a['faithful_total']} / {a['unfaithful_approved']}/{a['unfaithful_total']} | "
                 f"{b['faithful_approved']}/{b['faithful_total']} / {b['unfaithful_approved']}/{b['unfaithful_total']} |")
    d, ci = tm["deployed"], tm["deployed_bootstrap_95"]
    L += ["", f"## Deployed ({tm['deployed_policy']} policy)", "",
          f"- Approve if score >= {tm['approve_threshold']:.4f}; reject below {tm['reject_threshold']:.4f}; "
          f"AMBIGUOUS between. Precision target {pct(tm['precision_target'])} "
          f"{'reached' if tm['precision_target_reached_on_train_dev'] else 'NOT reached'} on train+dev.",
          f"- Faithful rewrites approved: {d['faithful_approved']}/{d['faithful_total']} ({pct(d['faithful_recall'])}, "
          f"95% CI {ci.get('faithful_recall')}).",
          f"- Unfaithful rewrites approved: {d['unfaithful_approved']}/{d['unfaithful_total']} "
          f"({pct(d['false_approval_rate'])}, 95% CI {ci.get('false_approval_rate')}).",
          f"- Precision of approvals: {pct(d['faithful_precision'])}; macro-F1 {d['macro_f1']:.3f}.",
          f"- Three-way: {json.dumps(tm['three_way'])}."]
    if have_inc:
        i = tm["incumbent"]
        L += [f"- Incumbent bundle on the same rows: {i['faithful_approved']}/{i['faithful_total']} faithful, "
              f"{i['unfaithful_approved']}/{i['unfaithful_total']} unfaithful approved, precision "
              f"{pct(i['faithful_precision'])}, macro-F1 {i['macro_f1']:.3f}.",
              f"- Paired difference (deployed - incumbent), 95% CI: recall {ci.get('delta_faithful_recall')}, "
              f"false approvals {ci.get('delta_false_approval_rate')}."]
    r = tm["recall_policy"]
    L += [f"- At the two-thirds-recall operating point instead: {r['faithful_approved']}/{r['faithful_total']} "
          f"faithful, {r['unfaithful_approved']}/{r['unfaithful_total']} unfaithful approved, macro-F1 "
          f"{r['macro_f1']:.3f}.", "", "## 1. What gets through (test)", "",
          "| deterministic category | edits | faithful | new false approvals | incumbent false approvals |",
          "|---|---|---|---|---|"]
    for k, v in analysis["test"]["diff_category"].items():
        L.append(f"| {k} | {v['edits']} | {v['faithful']} | {v.get('new_false_approvals', 0)} | "
                 f"{v.get('incumbent_false_approvals', '-') if have_inc else '-'} |")
    L += ["", "Rows behind every number: test_predictions.csv, false_approvals_test.csv, oof_predictions_train_dev.csv.",
          "The test problems were inspected in earlier rounds; treat these as follow-up results, not a fresh test."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main(Path(sys.argv[1]))
