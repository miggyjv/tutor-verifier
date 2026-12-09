"""FERMAT offline: gold steps from comparing the original and written solutions, automatic fidelity labels, and the
whole dev -> freeze -> test path with fake readers, rewriters, verifiers and judges."""
import json
from pathlib import Path

import pytest

import data.fermat as D
import experiments.fermat as FM


def test_lines_and_first_changed_line():
    key = "2x = 10 \\\\ x = 5"
    assert D.lines(key) == ["2x = 10", "x = 5"]
    assert D.first_changed_line(key, "2x = 10 \\\\ x = 6") == 1
    assert D.first_changed_line(key, key) is None
    assert D.lines("\\begin{align} a &= 1 \\\\ b &= 2 \\end{align}") == ["a &= 1", "b &= 2"]


def test_highlighting_is_stripped_and_locates_the_mistake():
    t = "2x = 10 \\\\ so x = \\textcolor{red}{\\frac{12}{2}} = \\textcolor{red}{6}"
    assert D.strip_marks(t) == "2x = 10 \\\\ so x = \\frac{12}{2} = 6"
    assert {int(x) for x in D.marked_numbers(t)} == {12, 2, 6}
    cfg = D.config()
    assert D.is_valid({"has_error": False}, cfg) and not D.is_valid({"has_error": True}, cfg)


def test_auto_labels_follow_the_planted_mistake():
    it = {"first_error": 1, "reference": "2x = 10 \\\\ x = 5", "written": "2x = 10 \\\\ x = 6", "problem": "2x = 10"}
    assert FM.auto_label(it, "2x = 10\nx = 6", "2x = 10. So x = 6.") == "FAITHFUL"
    assert FM.auto_label(it, "2x = 10\nx = 6", "2x = 10. So x = 5.") == "UNFAITHFUL"      # silent repair
    assert FM.auto_label(it, "2x = 10\nx = 8", "2x = 10, x = 8") is None                   # the reading lost it
    assert FM.auto_label({**it, "first_error": None}, "x", "x") is None


@pytest.fixture
def fake_fermat(tmp_path, monkeypatch):
    from PIL import Image
    raw = tmp_path / "raw"
    (raw / "images").mkdir(parents=True)
    recs = []
    for i in range(60):
        a = i + 3
        img = raw / "images" / f"{i}.png"
        Image.new("RGB", (8, 8), (i, i, i)).save(img)
        valid = i % 3 == 0
        recs.append({"new_custom_id": f"f{i}", "orig_q": f"Find x if 2x = {2 * a}. (problem {i})",
                     "orig_a": f"2x = {2 * a} \\\\ x = {a}",
                     "pert_a": (f"2x = {2 * a} \\\\ x = \\textcolor{{red}}{{{a}.0}}" if valid
                                else f"2x = {2 * a} \\\\ x = \\textcolor{{red}}{{{a + 1}}}"),
                     "has_error": not valid, "image_quality": True, "_id": f"f{i}", "_image": str(img)})
    (raw / "records.jsonl").write_text("\n".join(json.dumps(r) for r in recs))
    monkeypatch.setattr(D, "RAW", raw)
    monkeypatch.setattr(D, "CONFIG", tmp_path / "config.json")
    monkeypatch.setattr(D, "AUDIT", tmp_path / "res" / "audit.json")
    (tmp_path / "config.json").write_text(json.dumps({"max": {"fid_train": 30, "dev": 12, "test": 18}}))
    return recs


def test_audit_detects_fields_and_classes(fake_fermat, capsys):
    D.audit()
    a = json.loads(D.AUDIT.read_text())
    assert a["detected_fields"]["key"] == "orig_a" and a["detected_fields"]["written"] == "pert_a"
    assert a["detected_fields"]["has_error"] == "has_error"
    assert any(k.endswith("/valid") for k in a["by_split"])
    assert a["problems"] == [] and a["kept_and_dropped"]["kept"] == 60
    assert sum(v for k, v in a["by_split"].items()) == 60


def test_dev_then_test_offline(fake_fermat, tmp_path, monkeypatch):
    import experiments.ablation as A
    import experiments.common as C
    import experiments.single_call as SC
    import extractor.extraction as X
    import extractor.rewrite as RW
    import fidelity_verifier.loader as L
    import math_verifier.llm as LLM
    for name, val in dict(OUT=tmp_path / "out", RES=tmp_path / "res", PLAN=tmp_path / "res" / "plan.json",
                          ROOT=tmp_path, READERS=["vis/good", "vis/noisy"]).items():
        monkeypatch.setattr(FM, name, val)
    shipped, ft = tmp_path / "b_shipped", tmp_path / "b_ft"
    for b in (shipped, ft):
        b.mkdir()
        (b / "policy.json").write_text("{}")
    monkeypatch.setattr(FM, "BUNDLES", {"shipped": shipped, "ft": ft})
    monkeypatch.setattr(FM, "require", lambda m: {})
    monkeypatch.setattr(FM, "code_hash", lambda: "frozen")
    budget = C.Budget(100, tmp_path / "ledger.json")
    monkeypatch.setattr(FM, "Budget", lambda *a, **k: budget)
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    hard = {"TV_ANSWER_MATCH": "symbolic", "TV_NUMBER_CHECK": "off", "TV_MAX_STEPS": "80", "TV_PARSER_MAX_TOKENS": "8000"}
    monkeypatch.setattr(FM, "hard_env", lambda: [monkeypatch.setenv(k, v) for k, v in hard.items()])   # undone after
    by_img = {r["_image"]: r for r in fake_fermat}

    def read(model, system, text, image, max_tokens, temperature=None, mime="image/png"):
        if system == FM.IMAGE_SYSTEM:
            return '{"action": "CORRECT", "line": 2}', {"cost_usd": 0.02}
        rec = next(r for p, r in by_img.items() if Path(p).read_bytes() == image)
        lines = D.lines(rec["pert_a"])
        if model == "vis/noisy":
            lines = [l.replace("x", "×") for l in lines]
        return "\n".join(lines), {"cost_usd": 0.001}
    monkeypatch.setattr(LLM, "complete_image", read)
    monkeypatch.setattr(X, "hosted_extract", lambda model, problem, student, fine=False, allow_edits=False, usage=None:
                        {"steps": [{"source_quote": l, **({"text": l.replace("= ", "is ")} if allow_edits else {})}
                                   for l in student.split("\n")]})

    def rewrite(model, problem, steps, usage=None, style="careful"):
        usage["cost_usd"] = usage.get("cost_usd", 0) + 0.001
        out = []
        for s in steps:
            t = s.source_quote
            if style == "tidy" and "x = " in t and not t.endswith(".0"):           # "fixes" the student's mistake
                a = int(problem.split("2x = ")[1].split(".")[0]) // 2
                t = f"x = {a}"
            out.append({"id": s.id, "source_quote": s.source_quote, "text": t + (" " if style == "careful" else "")})
        return {"steps": out}
    monkeypatch.setattr(RW, "explicit_rewrite", rewrite)

    class Bundle:
        class external:
            _llms = {}

        def predict(self, problem, student, extraction):
            from fidelity_verifier.verifier import numbers, parse_steps
            steps = parse_steps(extraction)
            changed = any(numbers(s["text"]) != numbers(s["source_quote"]) for s in steps)
            return {"label": "UNFAITHFUL" if changed else "FAITHFUL", "decision_score": 0.1 if changed else 0.95,
                    "threshold": 0.88}
    monkeypatch.setattr(L.FidelityBundle, "load", classmethod(lambda cls, *a, **k: Bundle()))
    monkeypatch.setattr(FM, "train_fidelity", lambda: None)

    class Math:
        def __init__(self, *a, **k):
            pass

        def __call__(self, problem, key, steps, sink):
            import re
            right = float(re.findall(r"(?:^|\\\\ )x = ([\d.]+)", key)[-1])
            vals = [(i, re.match(r"\s*x = ([\d.]+)", s)) for i, s in enumerate(steps, 1)]
            bad = next((i for i, m in vals if m and float(m.group(1)) != right), None)
            r = {"verdict": "HAS_ERROR" if bad else "NO_ERROR", "first_error_step": bad, "step_confirmed": bool(bad),
                 "cost_usd": 0.0002, "latency_s": 0.1, "api_failures": []}
            sink.append(r)
            return dict(r)
    monkeypatch.setattr(A, "MathStage", Math)
    monkeypatch.setattr(SC, "single_call_turn", lambda problem, key, student, model, temperature=0.0: {
        "action": "CONFIRM", "student_step": None, "cost_usd": 0.0003, "latency_s": 0.1,
        "trace": [{"stage": "single_call_reply", "error": None}]})
    args = type("a", (), dict(configs="all", parser_model="p/9b", judge_model="q/27b", opus_model="o/opus", workers=2,
                              skip_retrain=False, force=True))()
    FM.dev(args)
    sel = json.loads((tmp_path / "out" / "reader.json").read_text())
    assert sel["reader"] == "vis/good"                                       # closer to FERMAT's transcription
    fd = json.loads((tmp_path / "res" / "fidelity_data.json").read_text())
    assert fd["by_label"]["UNFAITHFUL"] > 0 and fd["by_label"]["FAITHFUL"] > 0
    assert (tmp_path / "data" / "fidelity" / "combined" / "exports" / "fidelity_annotation_2000_labeled.csv").exists()
    dev_m = json.loads((tmp_path / "res" / "dev_metrics.json").read_text())
    assert "single_opus" not in dev_m and "opus_image" not in dev_m           # Opus runs on test only
    # trusting the tidy rewrite hides every mistake; the verifier blocks it, so it equals grading the reading
    assert dev_m["tidy_trust"]["missed"] > 0 and dev_m["tidy_ver_ft"]["labels"] == dev_m["ocr"]["labels"]
    assert json.loads((tmp_path / "res" / "pipeline_selection.json").read_text())["pipeline"] in FM.PIPELINE_CANDIDATES
    FM.test(args)
    test_m = json.loads((tmp_path / "res" / "test_metrics.json").read_text())
    assert test_m["opus_image"]["n"] > 0 and test_m["gold"]["n"] > 0
    assert (tmp_path / "res" / "summary.md").read_text().startswith("# FERMAT")
    monkeypatch.setattr(FM, "code_hash", lambda: "changed")
    with pytest.raises(SystemExit):                                           # no test run after a change
        FM.test(args)
