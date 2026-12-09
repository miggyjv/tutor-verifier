"""Version 2 offline: the judge names the wrong words, the controller narrows to them, the 27B rewriter's reply
handling, the ensemble rules, the dev-split segmentation choice, and a whole v2 ablation run with fake calls."""
import json

import pytest

import experiments.ablation as A
import experiments.common as C
from controller.controller import run_tutor
from controller.ensemble import agree, combine
from extractor.extraction import sentence_split
from extractor.rewrite import parse_rewrite
from math_verifier.answer_key_judge import build_prompt, parse_quote, parse_reply, quote_for


def test_quote_prompt_and_parsing():
    system, _ = build_prompt("p", "k", ["a", "b"], "key+quote")
    assert '"wrong_words"' in system
    t = 'Step 1: OK\nStep 2: WRONG - sum\n{"first_error_step": 2, "wrong_words": "1 + 3 + 4 = 8"}'
    assert parse_reply(t, 2) == 2 and parse_quote(t) == "1 + 3 + 4 = 8"
    assert parse_reply('{"first_error_step": null}', 2) is None and parse_quote('{"first_error_step": null}') is None
    assert parse_reply('{"first_error_step": 7}', 2) == "?"
    assert parse_reply("Step 2: WRONG - cut off", 2) == 2                     # no JSON: first WRONG line
    assert quote_for([t, t], [1, 2], 2) == "1 + 3 + 4 = 8" and quote_for([t], [1], 2) is None


STUDENT = "I had 8 pencils and gave away 2, so I had 8 - 2 = 5 left. Then I bought 3 more, giving 5 + 3 = 8."


def test_controller_narrows_to_the_wrong_words_and_keeps_offsets():
    def mv(quote):
        return lambda p, k, s: {"verdict": "HAS_ERROR", "first_error_step": 1, "step_confirmed": True, "quote": quote}
    one = {"steps": [{"source_quote": STUDENT}]}
    r = run_tutor("p", "k", STUDENT, math_verify=mv("8 - 2 = 5"), initial_extraction=one)
    s = r["student_step"]
    assert STUDENT[s["start"]:s["end"]] == "8 - 2 = 5" and "“8 - 2 = 5”" in r["feedback"]
    for bad in ("words the student never wrote", None):                       # cannot anchor: the whole step
        r = run_tutor("p", "k", STUDENT, math_verify=mv(bad), initial_extraction=one)
        assert r["student_step"]["end"] - r["student_step"]["start"] == len(STUDENT)


def test_rewrite_reply_keeps_quotes_and_falls_back():
    steps = sentence_split("I had 8. I gave 2 away so I have 5.")
    c = parse_rewrite('{"steps": [{"id": "S1", "text": "I had 8."}, {"id": "S2", "text": "I gave 2 away so I have 8 - 2 = 5."}]}', steps)
    assert [x["source_quote"] for x in c["steps"]] == [s.source_quote for s in steps]
    assert c["steps"][1]["text"] == "I gave 2 away so I have 8 - 2 = 5."
    c = parse_rewrite('{"steps": [{"id": "S1", "text": "I had 8."}]}', steps)    # a missing step keeps its quote
    assert c["steps"][1]["text"] == steps[1].source_quote
    assert parse_rewrite("not json", steps) is None


def T(action, span=None):
    return {"action": action, "student_step": span}


def test_ensemble_rules():
    assert agree(T("CORRECT", [0, 10]), T("CORRECT", [5, 20])) and not agree(T("CORRECT", [0, 10]), T("CORRECT", [10, 20]))
    assert agree(T("CONFIRM"), T("CONFIRM")) and not agree(T("CONFIRM"), T("CORRECT", [0, 5]))
    out, info = combine(T("CORRECT", [0, 30]), T("CORRECT", [5, 12]))
    assert info["route"] == "agree" and out["student_step"] == [5, 12]       # the more precise span
    called = []
    out, info = combine(T("CONFIRM"), T("CORRECT", [0, 9]), lambda: called.append(1) or T("CORRECT", [2, 8]))
    assert info["route"] == "third_sides_with_raw" and out["action"] == "CORRECT" and out["student_step"] == [2, 8]
    out, info = combine(T("CONFIRM"), T("CORRECT", [0, 9]), lambda: T("CONFIRM"))
    assert info["route"] == "third_sides_with_pipeline" and out["action"] == "CONFIRM"
    out, info = combine(T("CORRECT", [0, 5]), T("CORRECT", [20, 30]), lambda: T("CONFIRM"))
    assert info["route"] == "no_majority" and out["action"] == "CLARIFY" and out["student_step"] == [0, 5]
    out, info = combine(T("CONFIRM"), T("CONFIRM"), lambda: pytest.fail("no tie-breaker when they agree"))


def test_selection_uses_dev_only(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "OUTPUTS", tmp_path / "out")
    monkeypatch.setattr(A, "RESULTS", tmp_path / "res")
    monkeypatch.setattr(A, "SELECTION", tmp_path / "out" / "ablation" / "selection.json")
    def rows(split, seg, good):
        c = C.JsonlCache(tmp_path / "out" / "ablation" / split / f"v2seg_{seg}.jsonl")
        for i in range(10):
            c.put(str(i), {"id": str(i), "gold_first_error": None, "gold_spans": [], "action": "CONFIRM" if i < good else "CORRECT",
                           "student_step": [0, 1]})
    for split in A.DEV_SPLITS:
        rows(split, "fine", 6)
        rows(split, "sentences", 8)
    A.select(None)
    assert json.loads(A.SELECTION.read_text())["segmentation"] == "sentences"
    assert A.resolve_seg("auto") == "sentences" and A.resolve_seg("fine") == "fine"


def test_whole_v2_run_offline(tmp_path, monkeypatch):
    """Sentence segmentation, a fake 27B rewriter that silently repairs the mistake, a fake fidelity verifier that
    rejects it, a fake judge that names the wrong words, and the ensemble on top."""
    import extractor.rewrite as RW
    import fidelity_verifier.loader as L
    import experiments.single_call as SC
    for mod in (C, A):
        monkeypatch.setattr(mod, "OUTPUTS", tmp_path / "out")
    monkeypatch.setattr(A, "RESULTS", tmp_path / "res")
    sel = tmp_path / "out" / "ablation" / "selection.json"
    monkeypatch.setattr(A, "SELECTION", sel)
    C.write_json(sel, {"segmentation": "sentences"})
    items = [{"id": "t1", "problem_key": "p1", "problem": "8 pencils, give 2, buy 3", "reference": "8 - 2 = 6, 6 + 3 = 9",
              "steps": ["I had 8 pencils.", "I gave away 2, so 8 - 2 = 5 left, which I noted down.", "Then 5 + 3 = 8."],
              "first_error": 1},
             {"id": "t2", "problem_key": "p2", "problem": "3 boxes of 4", "reference": "3 * 4 = 12",
              "steps": ["There are 3 boxes.", "So 3 * 4 = 12 pens."], "first_error": None}]
    monkeypatch.setattr(A, "load_split", lambda split: items)
    turns = [C.as_turn(i) for i in items]

    def fake_rewrite(model, problem, steps, usage=None):
        usage["cost_usd"] = usage.get("cost_usd", 0) + 0.0008
        return {"steps": [{"id": s.id, "source_quote": s.source_quote, "text": s.source_quote.replace("= 5", "= 6")}
                          for s in steps]}

    class FakeLLM:
        cost = 0.0

    class FakeBundle:
        class external:
            _llms = {"j": FakeLLM()}

        def predict(self, problem, student, extraction):
            self.external._llms["j"].cost += 0.0005
            repaired = any(s["text"] != s["source_quote"] for s in extraction["steps"])
            return {"label": "UNFAITHFUL" if repaired else "FAITHFUL", "decision_score": 0.1, "threshold": 0.88}
    import extractor.extraction as X
    monkeypatch.setattr(X, "hosted_extract", lambda model, problem, student, fine=False, usage=None, **k:
                        {"steps": [{"source_quote": x.source_quote} for x in sentence_split(student)]})
    monkeypatch.setattr(RW, "explicit_rewrite", fake_rewrite)
    monkeypatch.setattr(L.FidelityBundle, "load", classmethod(lambda cls, *a, **k: FakeBundle()))

    class FakeMath:
        def __init__(self, *a, **k):
            pass

        def __call__(self, p, k, steps, sink):
            bad = next((i for i, s in enumerate(steps, 1) if "= 5" in s), None)
            r = {"verdict": "HAS_ERROR" if bad else "NO_ERROR", "first_error_step": bad, "step_confirmed": bool(bad),
                 "quote": "8 - 2 = 5" if bad else None, "cost_usd": 0.0002, "latency_s": 1.0, "api_failures": []}
            sink.append(r)
            return dict(r)
    monkeypatch.setattr(A, "MathStage", FakeMath)

    def fake_single(problem, key, student, model, temperature=0.0):
        a = student.find("8 - 2 = 5")
        out = {"action": "CORRECT", "student_step": {"start": a, "end": a + 9}} if a >= 0 else \
            {"action": "CONFIRM", "student_step": None}
        return {**out, "trace": [{"stage": "single_call_reply", "error": None}], "cost_usd": 0.0002, "latency_s": 1.0}
    monkeypatch.setattr(SC, "single_call_turn", fake_single)
    args = type("a", (), dict(split="test", workers=2, parser_model="p", judge_model="j", opus_model="o",
                              fidelity_bundle=None, configs="v2", limit=None, force=True))()
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.setattr(A, "require", lambda m: {"prompt": 0, "completion": 0})
    monkeypatch.setattr(A, "call_cost", lambda *a: 0.0)
    budget = C.Budget(10, tmp_path / "ledger.json")
    monkeypatch.setattr(A, "Budget", lambda *a, **k: budget)
    A.run(args)
    A.score(type("a", (), dict(split="test"))())
    m = json.loads((tmp_path / "res" / "ablation" / "test" / "metrics.json").read_text())["configs"]
    right = {"confirm_valid": 1, "correct_right_step": 1}
    assert m["v2_quotes_llm"]["labels"] == right                          # narrowed to the wrong words: right step
    assert m["v2_quotes_llm"]["narrowed_corrections"] == 1
    assert m["v2_llm_only"]["labels"] == {"confirm_valid": 1, "false_confirm_wrong": 1}   # trusted repair hides it
    assert m["v2_llm_fidelity"]["labels"] == right and m["v2_full"]["labels"] == right   # the gate rejects it
    assert m["v2_full_ens"]["labels"] == right and m["v2_full_ens"]["ensemble_routes"] == {"agree": 2}
    assert m["v2_full_ens"]["vs_single_27b"]["p"] == 1.0
