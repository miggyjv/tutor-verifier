"""The HTTP API with a fake engine (no model calls)."""
import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

import deployment.app as app_module
from controller.controller import run_tutor


class FakeEngine:
    policy, rule, parser_model, math_model, offline = "guarded", "v4", "p", "m", True
    bundle, bundle_error = object(), None

    def turn(self, problem, answer_key, student, policy, rule):
        def mv(p, k, steps):
            bad = next((i for i, s in enumerate(steps, 1) if "= 5" in s), None)
            return {"verdict": "HAS_ERROR" if bad else "NO_ERROR", "first_error_step": bad,
                    "step_confirmed": bool(bad), "backing": "number check", "cost_usd": 0.0004}
        return run_tutor(problem, answer_key, student, math_verify=mv, policy="verbatim")


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(app_module, "_engine", FakeEngine())
    return TestClient(app_module.app)


def test_health_and_config(client):
    assert client.get("/healthz").json()["ok"] is True
    assert "graded-edits" in client.get("/v1/config").json()["policies"]
    assert "trusted-edits" not in client.get("/v1/config").json()["policies"]


def test_turn_points_at_the_students_span(client):
    student = "I started with 8 pencils.\nI gave 2 away: 8 - 2 = 5."
    r = client.post("/v1/turn", json={"problem": "8 pencils, give away 2", "answer_key": "8 - 2 = 6",
                                      "student": student, "trace": True})
    body = r.json()
    assert r.status_code == 200 and body["action"] == "CORRECT"
    s = body["student_step"]
    assert student[s["start"]:s["end"]] == "I gave 2 away: 8 - 2 = 5."
    assert body["math"]["backing"] == "number check" and body["cost_usd"] == 0.0004 and "trace" in body


def test_rejects_bad_input(client):
    assert client.post("/v1/turn", json={"problem": "", "answer_key": "x", "student": "y"}).status_code == 422
    assert client.post("/v1/turn", json={"problem": "p", "answer_key": "k", "student": "s",
                                         "policy": "trusted-edits"}).status_code == 422


def test_v2_engine_with_ensemble(monkeypatch):
    """TUTOR_SEGMENTATION=sentences, TUTOR_POINT_WORDS, TUTOR_ENSEMBLE: sentence steps, narrowed pointer, and a
    raw-text call that agrees, all without model calls."""
    import deployment.app as A
    import experiments.single_call as SC
    for k, v in dict(TUTOR_SEGMENTATION="sentences", TUTOR_POINT_WORDS="1", TUTOR_ENSEMBLE="1").items():
        monkeypatch.setenv(k, v)
    e = A.Engine()
    e.verifiers["v4"] = lambda p, k, s: {"verdict": "HAS_ERROR", "first_error_step": 2, "step_confirmed": True,
                                         "quote": "8 - 2 = 5"}
    student = "I started with 8 pencils. I gave 2 away, so 8 - 2 = 5 were left."
    a = student.find("8 - 2 = 5")
    monkeypatch.setattr(SC, "single_call_turn", lambda *x, **k: {"action": "CORRECT",
                        "student_step": {"start": a, "end": a + 9}, "cost_usd": 0, "latency_s": 0, "trace": []})
    out = e.turn("p", "8 - 2 = 6", student, "guarded", "v4")
    s = out["student_step"]
    assert out["action"] == "CORRECT" and student[s["start"]:s["end"]] == "8 - 2 = 5"
    assert out["trace"][-1] == {"stage": "ensemble", "route": "agree"} and "“8 - 2 = 5”" in out["feedback"]
