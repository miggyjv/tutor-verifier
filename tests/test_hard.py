"""Hard mode offline: key matching against the source datasets, the balanced test sample, symbolic final-answer
matching and the hard-mode switches."""
import json

import pytest

import data.hard as H


@pytest.fixture
def raw(tmp_path, monkeypatch):
    monkeypatch.setattr(H, "RAW", tmp_path)
    pb, math = [], []
    for i in range(40):
        prob = f"Compute $x_{{{i}}}$ when $x^2 = {i * i}$ and x is positive."
        math.append({"problem": prob, "solution": f"Since $x^2={i*i}$, $x = \\boxed{{{i}}}$.", "level": "5", "type": "Algebra"})
        pb.append({"id": f"math-{i}", "generator": "m", "problem": prob + ("  " if i % 3 else ""),
                   "steps": [f"We have $x^2 = {i*i}$.", f"So $x = {i if i % 2 else i + 1}$."], "label": -1 if i % 2 else 1,
                   "final_answer_correct": bool(i % 2)})
    pb.append({"id": "math-x", "generator": "m", "problem": "A problem nobody has a key for.", "steps": ["1"], "label": -1})
    (tmp_path / "processbench_math.json").write_text(json.dumps(pb))
    (tmp_path / "math_test.json").write_text(json.dumps(math))
    return tmp_path


def test_keys_match_by_problem_text_and_unmatched_are_dropped(raw):
    items, audit = H.keyed("math")
    assert audit["dropped"] == 1 and len(items) == 40
    it = next(x for x in items if x["id"] == "math:math-3")
    assert "\\boxed{3}" in it["reference"] and it["first_error"] is None
    assert next(x for x in items if x["id"] == "math:math-4")["first_error"] == 1


def test_balanced_test_and_dev_halves_do_not_share_problems(raw, monkeypatch):
    monkeypatch.setattr(H, "PER_CLASS", 5)
    test, dev = H.load("hard_math"), H.load("hard_math_dev")
    assert not {t["problem_key"] for t in test} & {d["problem_key"] for d in dev}
    assert sum(t["first_error"] is None for t in test) == 5 and sum(t["first_error"] is not None for t in test) == 5


def test_symbolic_matching_is_off_by_default_and_on_in_hard_mode(monkeypatch):
    pytest.importorskip("math_verify")
    from math_verifier.v3 import answer_matches
    monkeypatch.delenv("TV_ANSWER_MATCH", raising=False)
    key = "Hence $\\boxed{2\\sqrt{2}}$."
    assert not answer_matches(["so $x = \\sqrt{8}$"], key)            # numeric mode compares 8 with 2
    monkeypatch.setenv("TV_ANSWER_MATCH", "symbolic")
    assert answer_matches(["We get", "so $x = \\sqrt{8}$"], key)
    assert not answer_matches(["so $x = \\sqrt{2}$"], key)


def test_hard_switches():
    import os
    from experiments.ablation import HARD_ENV, apply_hard
    from extractor.extraction import max_steps
    from math_verifier.answer_key_judge import number_check_step
    saved = {k: os.environ.pop(k) for k in HARD_ENV if k in os.environ}
    try:
        assert number_check_step("8 pencils", "8 - 2 = 6", ["8 - 2 = 5"]) == 1 and max_steps() == 40
        apply_hard("test")
        assert max_steps() == 40
        apply_hard("hard_omni")
        assert number_check_step("8 pencils", "8 - 2 = 6", ["8 - 2 = 5"]) is None and max_steps() == 80
    finally:
        for k in HARD_ENV:
            os.environ.pop(k, None)
        os.environ.update(saved)


def test_hard_plan_scales_costs_and_runs_opus_last(monkeypatch, capsys, tmp_path):
    import experiments.ablation as A
    import experiments.common as C
    import experiments.run_hard as RH
    monkeypatch.setattr(RH, "load_split", lambda split: [None] * 300)
    monkeypatch.setattr(A, "call_cost", lambda model, i, o: 1e-6 * (i + 5 * o))
    monkeypatch.setattr(RH, "Budget", lambda *a, **k: C.Budget(100, tmp_path / "l.json"))
    RH.main(["--plan"])
    out = capsys.readouterr().out
    lines = [l for l in out.splitlines() if l.startswith("  hard_")]
    assert len(lines) == 6 and all("Opus" in l for l in lines[3:]) and not any("Opus" in l for l in lines[:3])
    args = type("a", (), dict(split="hard_math", judge_model="j", opus_model="o"))()
    easy = type("a", (), dict(split="test", judge_model="j", opus_model="o"))()
    assert A.estimate(300, ["single_27b"], args) == pytest.approx(4 * A.estimate(300, ["single_27b"], easy))
