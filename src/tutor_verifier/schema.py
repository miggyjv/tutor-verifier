"""Pydantic models for docs/claim-schema.md. The doc is the spec; this mirrors it."""
from __future__ import annotations
from typing import Literal, Optional
from pydantic import BaseModel, Field, field_validator, model_validator

Source = Literal["enrichment", "tutor_said", "student_said", "problem_text"]
Kind = Literal["given", "step", "conclusion", "endorsement", "method"]
Rel = Literal["=", "!=", "<", ">", "<=", ">="]
Status = Literal["correct", "incorrect", "follows_from_error", "unresolved"]
Reason = Literal["missing_problem", "missing_referent", "missing_student_value", "ambiguous_reading", "unparseable"]


class Problem(BaseModel):
    text: str
    source: Source
    turn: Optional[int] = None


class Quantity(BaseModel):
    id: str
    name: str
    value: str
    unit: Optional[str] = None
    source: Source
    turn: Optional[int] = None


class Board(BaseModel):
    problem: Optional[Problem] = None
    quantities: list[Quantity] = Field(default_factory=list)

    @field_validator("quantities", mode="before")
    @classmethod
    def _none_is_empty(cls, v):
        return [] if v is None else v


class Formal(BaseModel):
    lhs: str
    rel: Rel
    rhs: str


class Hypothesis(BaseModel):
    reading: str = ""
    formal: Optional[Formal] = None

    @model_validator(mode="before")
    @classmethod
    def _nest_flat_formal(cls, v):
        # The LLM sometimes writes {"lhs":..,"rel":..,"rhs":..,"reading":..} instead of nesting under "formal".
        if isinstance(v, dict) and "formal" not in v and {"lhs", "rel", "rhs"} <= set(v):
            v = {"reading": v.get("reading", ""), "formal": {k: v[k] for k in ("lhs", "rel", "rhs")}}
        return v


class Unresolved(BaseModel):
    reason: Reason
    missing: str
    hypotheses: list[Hypothesis] = Field(default_factory=list)

    @field_validator("hypotheses", mode="before")
    @classmethod
    def _none_is_empty(cls, v):
        return [] if v is None else v


class Rationale(BaseModel):
    computed: Optional[str] = None
    stated: Optional[str] = None
    because_of: Optional[str] = None
    pivot: str


class Claim(BaseModel):
    id: str
    span: str
    kind: Kind
    formal: Optional[Formal] = None
    approximate: bool = False
    depends_on: list[str] = Field(default_factory=list)

    @field_validator("depends_on", mode="before")
    @classmethod
    def _none_is_empty(cls, v):
        return [] if v is None else v

    @field_validator("approximate", mode="before")
    @classmethod
    def _none_is_false(cls, v):
        return False if v is None else v
    status: Optional[Status] = None
    unresolved: Optional[Unresolved] = None
    rationale: Optional[Rationale] = None


class Extraction(BaseModel):
    case_id: str
    board: Board
    claims: list[Claim]
