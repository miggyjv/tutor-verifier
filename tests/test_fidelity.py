"""The shipped fidelity bundle and the training helpers, without model calls."""
import json
from pathlib import Path

import numpy as np
import pytest

from fidelity_verifier import verifier as F
from fidelity_verifier.loader import FidelityBundle

BUNDLE = Path(__file__).resolve().parents[1] / "fidelity_verifier" / "bundle"
PROBLEM = "Sam has 4 boxes of 3 pens. How many pens?"
STUDENT = "Sam has 4 boxes of 3 pens.\nSo Sam has 4 x 3 = 12 pens."


def judge_says(monkeypatch, different: bool, kind="number", llm_class=None):
    def generate(self, requests, progress=None):
        out = []
        for r in requests:
            if r["system"] == F.JUDGE_SYSTEM:
                ids = [l.strip() for l in r["user"].splitlines() if l.strip()[:1] == "S" and l.strip()[1:].isdigit()]
                lines = "\n".join(f"{i}: {'DIFFERENT - ' + kind + ' - x' if different else 'SAME'}" for i in ids)
                out.append([lines + "\n" + json.dumps({"different": {i: [kind] for i in ids} if different else {}})]
                           * r["n"])
            else:
                out.append(['{"items": []}'])
        return out
    monkeypatch.setattr(llm_class or F.LLM, "generate", generate)


def test_bundle_module_is_the_library():
    lib = (BUNDLE.parent / "verifier.py").read_text()
    assert (BUNDLE / "fidelity_verifier.py").read_text() == lib


def test_shipped_policy_is_the_chosen_variant():
    p = json.loads((BUNDLE / "policy.json").read_text())
    assert (p["combiner"], p["policy"], p["judge_veto"]) == ("logistic, sign-constrained", "marginal", True)
    assert p["uses_judge"] and not p["uses_nli"] and not p["uses_code"]
    assert p["enabled_rules"] == ["number_invented", "operation_swapped"]


def test_bundle_loads_and_decides(monkeypatch):
    sklearn = pytest.importorskip("sklearn")
    if sklearn.__version__ != "1.6.1":
        pytest.skip("the shipped combiner is a scikit-learn 1.6.1 pickle")
    v = FidelityBundle.load(BUNDLE)
    llm = v.external.__class__.load.__func__.__globals__["LLM"]     # the bundle's own module, not the library
    copy = {"steps": [{"source_quote": "Sam has 4 boxes of 3 pens."}, {"source_quote": "So Sam has 4 x 3 = 12 pens."}]}
    assert v.predict(PROBLEM, STUDENT, copy)["label"] == "FAITHFUL"
    reword = {"steps": [{"source_quote": "Sam has 4 boxes of 3 pens.", "text": "Sam owns 4 boxes, each with 3 pens."},
                        {"source_quote": "So Sam has 4 x 3 = 12 pens."}]}
    judge_says(monkeypatch, False, llm_class=llm)
    assert v.predict(PROBLEM, STUDENT, reword)["label"] == "FAITHFUL"
    judge_says(monkeypatch, True, llm_class=llm)
    assert v.predict(PROBLEM, STUDENT, reword)["label"] == "UNFAITHFUL"
    invented = {"steps": [{"source_quote": "Sam has 4 boxes of 3 pens."},
                          {"source_quote": "So Sam has 4 x 3 = 12 pens.", "text": "So Sam has 4 x 3 = 12 pens, plus 713."}]}
    out = v.predict(PROBLEM, STUDENT, invented)
    assert out["label"] == "UNFAITHFUL" and out["reasons"] == ["rule: number_invented"]


def test_veto_overrides_an_approval(monkeypatch):
    v = F.FidelityVerifier.__new__(F.FidelityVerifier)

    class Always:
        def predict_proba(self, x):
            return np.array([[0.01, 0.99]])
    v.policy = {**json.loads((BUNDLE / "policy.json").read_text()), "judge_veto": True}
    v.combiner, v.nli, v._llms, v.folder = Always(), None, {}, BUNDLE
    reword = {"steps": [{"source_quote": "Sam has 4 boxes of 3 pens.", "text": "Sam owns 4 boxes of 3 pens."},
                        {"source_quote": "So Sam has 4 x 3 = 12 pens."}]}
    judge_says(monkeypatch, True, "addition")
    assert v.predict(PROBLEM, STUDENT, reword)["label"] == "UNFAITHFUL"
    v.policy["judge_veto"] = False
    assert v.predict(PROBLEM, STUDENT, reword)["label"] == "FAITHFUL"


def test_rules_and_safe_arithmetic():
    ev = F.span_evidence("I subtracted 2: 8 - 2 = 5.", "I subtracted 2: 8 - 2 = 6.", STUDENT, PROBLEM)
    assert ev["number_lost"] and F.operation_swapped("So 8 + 2 = 10", "So 8 - 2 = 10")
    assert F.evaluate("(30 - 6) / 2") == 12
    for bad in ("__import__('os')", "9^9^9", "a+1"):
        with pytest.raises(ValueError):
            F.evaluate(bad)


def test_signed_logistic_respects_the_signs():
    from fidelity_verifier.train.fv4_fit import JUDGE_DOWN, fit_signed_logistic, marginal_threshold
    rng = np.random.default_rng(0)
    cols = ["max_diff_share", "max_type_addition", "max_token_similarity"]
    x = rng.random((300, 3))
    y = ((x[:, 1] > 0.5) | (x[:, 2] > 0.7)).astype(int)            # data that would want a POSITIVE addition weight
    w = fit_signed_logistic(x, y, cols).steps[2][1].coef_[0]
    assert all(w[i] <= 1e-9 for i, c in enumerate(cols) if c in JUDGE_DOWN)
    s = np.linspace(0, 1, 100)
    t = marginal_threshold((s > 0.6).astype(int), s, 0.8)
    assert 0.55 < t <= 0.65
