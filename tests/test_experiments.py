"""The experiment harness offline: scoring, the budget ledger, the math cache, and a whole ablation run with fake
model calls."""
import json
from pathlib import Path

import pytest

import experiments.ablation as A
import experiments.common as C


def row(gold, action, span=None, spans=((0, 10), (11, 20))):
    return {"id": "x", "gold_first_error": gold, "gold_spans": list(spans), "action": action, "student_step": span}


def test_outcomes_and_strict_localization():
    assert C.outcome(row(None, "CONFIRM")) == "confirm_valid"
    assert C.outcome(row(1, "CONFIRM")) == "false_confirm_wrong"
    assert C.outcome(row(1, "CORRECT", [11, 20])) == "correct_right_step"
    assert C.outcome(row(1, "CORRECT", [5, 15])) == "correct_wrong_step"          # under half inside the step
    assert C.outcome(row(1, "CORRECT", [0, 10]), golds=[0, 1]) == "correct_right_step"
    assert C.outcome(row(None, "CORRECT", [0, 10])) == "false_correct_valid"


def test_mcnemar():
    m = C.mcnemar([True] * 10 + [False] * 0, [False] * 10)
    assert (m["only_first"], m["only_second"]) == (10, 0) and m["p"] < 0.01
    assert C.mcnemar([True, False], [True, False])["p"] == 1.0


def test_budget_refuses_and_counts(tmp_path):
    b = C.Budget(1.0, tmp_path / "ledger.json")
    b.add(0.6)
    with pytest.raises(SystemExit):
        b.check(0.5, "too much")
    b.check(0.3, "fine")
    b.add(0.5)
    assert b.exhausted() and json.loads((tmp_path / "ledger.json").read_text())["spent_usd"] == 1.1


def test_math_stage_shares_identical_steps(tmp_path):
    calls = []

    def fn(p, k, s):
        calls.append(s)
        return {"verdict": "NO_ERROR", "cost_usd": 0.01, "latency_s": 1.0, "api_failures": []}
    st = A.MathStage.__new__(A.MathStage)
    st.kind, st.model, st.fn, st.budget, st.variant = "single", "m", fn, C.Budget(10, tmp_path / "l.json"), "key"
    st.cache, st.locks, st.lock = C.JsonlCache(tmp_path / "m.jsonl"), {}, __import__("threading").Lock()
    sink = []
    st("p", "k", ["a", "b"], sink)
    st("p", "k", ["a", "b"], sink)
    st("p", "k", ["a", "c"], sink)
    assert len(calls) == 2 and len(sink) == 3 and st.budget.spent == pytest.approx(0.02)


def test_whole_ablation_offline(tmp_path, monkeypatch):
    """Two turns through every pipeline config with a fake parser verdict, fake fidelity and fake math."""
    monkeypatch.setattr(C, "OUTPUTS", tmp_path / "out")
    monkeypatch.setattr(A, "OUTPUTS", tmp_path / "out")
    monkeypatch.setattr(A, "RESULTS", tmp_path / "res")
    items = [{"id": "t1", "problem_key": "p1", "problem": "8 pencils, give 2", "reference": "8 - 2 = 6",
              "steps": ["I had 8.", "8 - 2 = 5."], "first_error": 1},
             {"id": "t2", "problem_key": "p2", "problem": "3 boxes of 4", "reference": "3 * 4 = 12",
              "steps": ["3 boxes.", "3 * 4 = 12."], "first_error": None}]
    monkeypatch.setattr(A, "load_split", lambda split: items)
    args = type("a", (), dict(split="test", workers=2, parser_model="p", judge_model="j", opus_model="o"))()
    turns = [C.as_turn(i) for i in items]
    ext = C.JsonlCache(tmp_path / "out" / "ablation" / "test" / "extractions.jsonl")
    fid = C.JsonlCache(tmp_path / "out" / "ablation" / "test" / "fidelity.jsonl")
    ext.put("t1", {"candidate": {"steps": [{"source_quote": "I had 8."},
                                           {"source_quote": "8 - 2 = 5.", "text": "8 - 2 = 6."}]},
                   "cost_usd": 0.001, "latency_s": 0.5})
    ext.put("t2", {"candidate": {"steps": [{"source_quote": "3 boxes."}, {"source_quote": "3 * 4 = 12."}]},
                   "cost_usd": 0.001, "latency_s": 0.5})
    fid.put("t1", {"pred": {"label": "UNFAITHFUL", "decision_score": 0.1, "threshold": 0.88}, "cost_usd": 0.002,
                   "latency_s": 1.0})

    class Fake:
        def __call__(self, p, k, steps, sink):
            bad = next((i for i, s in enumerate(steps, 1) if "= 5" in s), None)
            r = {"verdict": "HAS_ERROR" if bad else "NO_ERROR", "first_error_step": bad, "step_confirmed": bool(bad),
                 "cost_usd": 0.0005, "latency_s": 1.0, "api_failures": []}
            sink.append(r)
            return dict(r)
    budget = C.Budget(10, tmp_path / "ledger.json")
    for name in ("llm_only", "llm_fidelity", "llm_math", "full", "quotes_llm", "quotes_math"):
        A.run_config(name, turns, ext, fid, {("single", "key"): Fake(), ("v4", "key"): Fake()}, args, budget)
    A.score(type("a", (), dict(split="test"))())
    m = json.loads((tmp_path / "res" / "ablation" / "test" / "metrics.json").read_text())["configs"]
    # trusting the silent repair confirms the wrong solution; the gate rejects it and the error is caught
    assert m["llm_only"]["labels"] == {"confirm_valid": 1, "false_confirm_wrong": 1}
    assert m["full"]["labels"] == {"confirm_valid": 1, "correct_right_step": 1}
    assert m["quotes_math"]["labels"] == m["full"]["labels"]
    assert m["full"]["rewritten_turns"]["n"] == 1
    # cost: parser for both turns, fidelity for t1 under gated configs, one math call per turn
    assert m["full"]["total_cost_usd"] == pytest.approx(0.001 * 2 + 0.002 + 0.0005 * 2)
    assert m["llm_only"]["total_cost_usd"] == pytest.approx(0.001 * 2 + 0.0005 * 2)
    rows = (tmp_path / "res" / "ablation" / "test" / "full_rows.csv").read_text()
    assert "I had 8" not in rows                                         # no student text in committed rows


def test_injected_items_use_new_and_borrowed_numbers(monkeypatch):
    import experiments.rewrites as R
    items = [{"id": "t1", "problem_key": "p1", "problem": "Sam has 8 pencils and 3 pens, and gives 2 pencils away on 7 days.",
              "reference": "6",
              "steps": ["I had 8.", "8 - 2 = 5."], "first_error": 1}]
    monkeypatch.setattr(R, "load_split", lambda split: items)
    out = R.injected_items("test")
    assert {o["kind"] for o in out} == {"invented", "borrowed"}
    for o in out:
        k = o["injected_step"]
        st = o["candidate"]["steps"][k]
        assert st["text"].startswith(st["source_quote"]) and st["text"] != st["source_quote"]


def test_stage1_parses_once_scores_rewrites_and_charges_the_ledger(tmp_path, monkeypatch):
    import extractor.extraction as X
    import fidelity_verifier.loader as L
    monkeypatch.setattr(A, "OUTPUTS", tmp_path / "out")
    calls = {"parse": 0, "fid": 0}

    def fake_extract(model, problem, student, allow_edits=False, usage=None):
        calls["parse"] += 1
        usage["cost_usd"] = 0.001
        a, b = student.split(" 8 - 2")
        return {"steps": [{"source_quote": a}, {"source_quote": "8 - 2" + b, "text": "8 - 2 = 6."}]}

    class FakeLLM:
        cost = 0.0

    class FakeVerifier:
        _llms = {"j": FakeLLM()}

    class FakeBundle:
        external = FakeVerifier()

        def predict(self, *a):
            calls["fid"] += 1
            self.external._llms["j"].cost += 0.002
            return {"label": "UNFAITHFUL", "decision_score": 0.1, "threshold": 0.88}
    monkeypatch.setattr(X, "hosted_extract", fake_extract)
    monkeypatch.setattr(L.FidelityBundle, "load", classmethod(lambda cls, *a, **k: FakeBundle()))
    turns = [C.as_turn({"id": "t1", "problem_key": "p", "problem": "p", "reference": "6",
                        "steps": ["I had 8.", "8 - 2 = 5."], "first_error": 1})]
    args = type("a", (), dict(split="test", workers=1, parser_model="p", fidelity_bundle=None))()
    budget = C.Budget(10, tmp_path / "ledger.json")
    ext, fid = A.extract_all(turns, args, budget)
    ext, fid = A.extract_all(turns, args, budget)                  # second run: all cached
    assert calls == {"parse": 1, "fid": 1}
    assert fid.get("t1")["pred"]["label"] == "UNFAITHFUL" and fid.get("t1")["cost_usd"] == pytest.approx(0.002)
    assert budget.spent == pytest.approx(0.003)


def test_single_call_turn_anchors_and_costs(monkeypatch):
    import experiments.single_call as SC
    student = "I had 8 pencils. I gave 2 away, so 8 - 2 = 5."
    monkeypatch.setattr(SC, "complete", lambda *a, **k: (
        '{"action": "CORRECT", "quote": "so 8 - 2 = 5.", "reason": "subtraction"}', {"cost_usd": 0.006}))
    out = SC.single_call_turn("p", "8 - 2 = 6", student, "anthropic/opus")
    assert out["action"] == "CORRECT" and out["cost_usd"] == 0.006
    assert student[out["student_step"]["start"]:out["student_step"]["end"]] == "so 8 - 2 = 5."
