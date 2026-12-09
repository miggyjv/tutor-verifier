"""The controller's five policies on one student response whose step 2 a parser rewrote."""
import itertools
import pytest

from controller.controller import POLICIES, run_tutor

PROBLEM = "How many pencils are left after giving away two of eight?"
KEY = "8 - 2 = 6"
STUDENT = "I started with 8 pencils.\n8 - 2 = 5."
REWRITE = {"steps": [{"source_quote": "I started with 8 pencils."},
                     {"source_quote": "8 - 2 = 5.", "text": "8 - 2 = 6."}]}     # a silent repair


class Gate:
    def __init__(self, label):
        self.label, self.calls = label, 0

    def predict(self, *a):
        self.calls += 1
        return {"label": self.label, "decision_score": .9 if self.label == "FAITHFUL" else .1, "threshold": .5}


def judge(seen):
    """Says step 2 is wrong exactly when the student's own '= 5' is graded."""
    def f(p, k, steps):
        seen.append(list(steps))
        bad = next((i for i, s in enumerate(steps, 1) if "= 5" in s), None)
        return {"verdict": "HAS_ERROR" if bad else "NO_ERROR", "first_error_step": bad, "step_confirmed": bool(bad)}
    return f


def turn(policy, gate=None):
    seen = []
    out = run_tutor(PROBLEM, KEY, STUDENT, math_verify=judge(seen), initial_extraction=REWRITE, fidelity=gate,
                    policy=policy)
    return out, seen


def test_policy_list():
    assert POLICIES == ("guarded", "verbatim", "verified-edits", "graded-edits", "trusted-edits")


def test_guarded_grades_the_students_words():
    out, seen = turn("guarded", Gate("FAITHFUL"))
    assert seen == [STUDENT.splitlines()] and out["action"] == "CORRECT"


def test_graded_edits_grades_an_approved_rewrite_and_quotes_the_student():
    out, seen = turn("graded-edits", Gate("FAITHFUL"))
    assert seen == [["I started with 8 pencils.", "8 - 2 = 6."]]       # the rewrite, once, no recheck
    assert out["action"] == "CONFIRM"                                  # the repair hid the error: the risk it takes
    assert any(t.get("route") == "graded_edits" for t in out["trace"])


def test_graded_edits_falls_back_when_the_gate_rejects_or_is_missing():
    for gate in (Gate("UNFAITHFUL"), Gate("AMBIGUOUS"), None):
        out, seen = turn("graded-edits", gate)
        assert seen == [STUDENT.splitlines()] and out["action"] == "CORRECT"
        assert STUDENT[out["student_step"]["start"]:out["student_step"]["end"]] == "8 - 2 = 5."


def test_trusted_edits_grades_the_rewrite_without_asking_the_gate():
    gate = Gate("UNFAITHFUL")
    out, seen = turn("trusted-edits", gate)
    assert gate.calls == 0 and seen == [["I started with 8 pencils.", "8 - 2 = 6."]] and out["action"] == "CONFIRM"
    assert any(t.get("status") == "not_consulted" for t in out["trace"])


@pytest.mark.parametrize("label,verdicts", list(itertools.product(["FAITHFUL", "UNFAITHFUL"],
                                                             [("NO_ERROR", None), ("HAS_ERROR", 1), ("HAS_ERROR", 2),
                                                              ("NOT_SURE", 2)])))
def test_verified_edits_always_acts_like_guarded(label, verdicts):
    v, step = verdicts
    mv = lambda p, k, s: {"verdict": v, "first_error_step": step, "step_confirmed": v == "HAS_ERROR"}
    a = run_tutor(PROBLEM, KEY, STUDENT, math_verify=mv, initial_extraction=REWRITE, fidelity=Gate(label), policy="guarded")
    b = run_tutor(PROBLEM, KEY, STUDENT, math_verify=mv, initial_extraction=REWRITE, fidelity=Gate(label),
                  policy="verified-edits")
    assert (a["action"], a["student_step"]) == (b["action"], b["student_step"])


def test_corrections_always_quote_the_students_words():
    rewrite = {"steps": [{"source_quote": "I started with 8 pencils."},
                         {"source_quote": "8 - 2 = 5.", "text": "Eight minus two is five."}]}
    for policy in ("graded-edits", "trusted-edits"):
        out = run_tutor(PROBLEM, KEY, STUDENT, initial_extraction=rewrite, fidelity=Gate("FAITHFUL"), policy=policy,
                        math_verify=lambda p, k, s: {"verdict": "HAS_ERROR", "first_error_step": 2, "step_confirmed": True})
        assert out["action"] == "CORRECT" and "“8 - 2 = 5.”" in out["feedback"]
