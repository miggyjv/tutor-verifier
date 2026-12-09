"""HTTP API for the tutor.

    uvicorn deployment.app:app --port 8000          (or: tutor serve, or: docker compose up)

POST /v1/turn   {"problem", "answer_key", "student", "policy"?, "rule"?}  ->  the turn: action, feedback, the student
                span it points at, the steps, what the math verdict rests on, and (with "trace": true) every stage
GET  /healthz   liveness, plus whether the fidelity bundle loaded
GET  /v1/config the defaults in use

Configuration (environment): OPENROUTER_API_KEY (required for live turns), TUTOR_POLICY (default guarded),
TUTOR_RULE (v4), TUTOR_PARSER_MODEL (qwen/qwen3.5-9b), TUTOR_MATH_MODEL (qwen/qwen3.8-27b),
TUTOR_FIDELITY_BUNDLE (fidelity_verifier/bundle), TUTOR_CODE_TAG (0).
Version 2 options (see experiments/ablation.py; all off by default):
  TUTOR_SEGMENTATION  span (default) | fine (the 9B's smallest steps) | sentences (no parser call)
  TUTOR_POINT_WORDS   1: the judge names the wrong words and corrections point at them
  TUTOR_REWRITE       1: a 27B rewrite of the steps, graded only where the fidelity verifier approves it
  TUTOR_ENSEMBLE      1: also one raw-text 27B call; a third reading breaks disagreements
"""
from __future__ import annotations
import os
from functools import partial
from pathlib import Path
from typing import Literal, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from controller.controller import POLICIES, run_tutor

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
SERVED_POLICIES = tuple(p for p in POLICIES if p != "trusted-edits")      # trusted-edits is for experiments only


class Engine:
    """Everything a turn needs, built once per process."""

    def __init__(self):
        from extractor.extraction import hosted_extract
        from math_verifier.answer_key_judge import verify
        from math_verifier.v3 import verify_v3
        from math_verifier.v4 import verify_v4
        self.policy = os.environ.get("TUTOR_POLICY", "guarded")
        self.rule = os.environ.get("TUTOR_RULE", "v4")
        self.parser_model = os.environ.get("TUTOR_PARSER_MODEL", "qwen/qwen3.5-9b")
        self.math_model = os.environ.get("TUTOR_MATH_MODEL", "qwen/qwen3.8-27b")
        tag = os.environ.get("TUTOR_CODE_TAG", "0") == "1"
        flag = lambda k: os.environ.get(k, "0") == "1"
        self.segmentation = os.environ.get("TUTOR_SEGMENTATION", "span")
        self.point_words, self.rewrite, self.ensemble = flag("TUTOR_POINT_WORDS"), flag("TUTOR_REWRITE"), flag("TUTOR_ENSEMBLE")
        variant = "key+quote" if self.point_words else "key"
        self.verifiers = {"v4": partial(verify_v4, model=self.math_model, tag=tag, variant=variant),
                          "v3": partial(verify_v3, model=self.math_model, tag=tag, variant=variant),
                          "v1": partial(verify, model=self.math_model, votes=5)}
        self.extract = lambda edits: partial(hosted_extract, self.parser_model, allow_edits=edits)
        self.bundle, self.bundle_error = None, None
        path = Path(os.environ.get("TUTOR_FIDELITY_BUNDLE", ROOT / "fidelity_verifier" / "bundle"))
        try:
            from fidelity_verifier.loader import FidelityBundle
            self.bundle = FidelityBundle.load(path)
        except Exception as exc:                     # the API still serves guarded and verbatim turns
            self.bundle_error = f"{type(exc).__name__}: {exc}"

    def turn(self, problem, answer_key, student, policy, rule):
        from concurrent.futures import ThreadPoolExecutor
        if not (self.segmentation != "span" or self.rewrite or self.ensemble):
            edits = policy in ("verified-edits", "graded-edits")
            return run_tutor(problem, answer_key, student, math_verify=self.verifiers[rule],
                             extractor=None if policy == "verbatim" else self.extract(edits),
                             fidelity=self.bundle if edits else None, policy=policy)
        with ThreadPoolExecutor(2) as pool:
            raw = pool.submit(self._raw, problem, answer_key, student, 0.0) if self.ensemble else None
            out = self._v2(problem, answer_key, student, policy, rule)
            if raw is not None:
                from controller.ensemble import combine
                from controller.head import feedback_for
                turn, info = combine(out, raw.result(), lambda: self._raw(problem, answer_key, student, 0.7))
                out = {**out, "action": turn["action"], "student_step": turn["student_step"],
                       "feedback": feedback_for(student, turn["action"], turn["student_step"])}
                out["trace"] = out["trace"] + [dict(stage="ensemble", **info)]
        return out

    def _raw(self, problem, answer_key, student, temperature):
        from experiments.single_call import single_call_turn
        return single_call_turn(problem, answer_key, student, self.math_model, temperature=temperature)

    def _v2(self, problem, answer_key, student, policy, rule):
        from extractor.extraction import ExtractionError, hosted_extract, sentence_split, validate
        from extractor.rewrite import explicit_rewrite
        if self.segmentation == "sentences":
            cand = {"steps": [{"source_quote": x.source_quote} for x in sentence_split(student)]}
        else:
            try:
                cand = hosted_extract(self.parser_model, problem, student, fine=self.segmentation == "fine")
            except (ValueError, RuntimeError, KeyError):
                cand = {"steps": []}                    # run_tutor falls back to sentences
        if self.rewrite and self.bundle is not None:
            try:
                steps = validate(cand, student)
            except (ExtractionError, ValueError, KeyError):
                steps = sentence_split(student)
            cand, policy = explicit_rewrite(self.math_model, problem, steps), "graded-edits"
        return run_tutor(problem, answer_key, student, math_verify=self.verifiers[rule], initial_extraction=cand,
                         fidelity=self.bundle if policy in ("verified-edits", "graded-edits") else None, policy=policy)


class TurnIn(BaseModel):
    problem: str = Field(min_length=1)
    answer_key: str = Field(min_length=1, description="a worked reference solution ending in its final answer")
    student: str = Field(description="the student's response, as written")
    policy: Optional[Literal[SERVED_POLICIES]] = None
    rule: Optional[Literal["v4", "v3", "v1"]] = None
    trace: bool = False


app = FastAPI(title="Evidence-aware math tutor", version="1.0.0")
_engine: Engine | None = None


def engine() -> Engine:
    global _engine
    if _engine is None:
        _engine = Engine()
    return _engine


@app.get("/healthz")
def healthz():
    e = engine()
    return {"ok": True, "fidelity_bundle_loaded": e.bundle is not None, "fidelity_bundle_error": e.bundle_error,
            "api_key_set": bool(os.environ.get("OPENROUTER_API_KEY"))}


@app.get("/v1/config")
def config():
    e = engine()
    return {"policy": e.policy, "rule": e.rule, "parser_model": e.parser_model, "math_model": e.math_model,
            "policies": list(SERVED_POLICIES), "segmentation": getattr(e, "segmentation", "span"),
            "point_words": getattr(e, "point_words", False), "rewrite": getattr(e, "rewrite", False),
            "ensemble": getattr(e, "ensemble", False)}


@app.post("/v1/turn")
def turn(body: TurnIn):
    e = engine()
    policy, rule = body.policy or e.policy, body.rule or e.rule
    if policy in ("verified-edits", "graded-edits") and e.bundle is None:
        raise HTTPException(503, f"policy {policy} needs the fidelity bundle, which did not load: {e.bundle_error}")
    if policy != "verbatim" and not os.environ.get("OPENROUTER_API_KEY") and not getattr(e, "offline", False):
        raise HTTPException(503, "OPENROUTER_API_KEY is not set")
    out = e.turn(body.problem, body.answer_key, body.student, policy, rule)
    result = {k: out[k] for k in ("action", "feedback", "policy", "student_step", "steps")}
    m = out.get("math") or {}
    result["math"] = {k: m.get(k) for k in ("verdict", "first_error_step", "step_confirmed", "backing", "readings")}
    result["cost_usd"] = round((out.get("usage") or {}).get("reported_math_cost_usd", 0.0), 6)
    if body.trace:
        result["trace"] = out["trace"]
    return result
