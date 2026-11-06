"""Every hand-written trace must validate against the schema and check to all-correct
(they are traces of correct tutor bursts), except where the note says otherwise."""
import json
from pathlib import Path
import pytest
from tutor_verifier.schema import Extraction
from tutor_verifier.check import check

TRACES = sorted((Path(__file__).resolve().parents[1] / "data" / "traces").glob("*.json"))


@pytest.mark.parametrize("path", TRACES, ids=[p.stem for p in TRACES])
def test_trace_validates_and_checks(path):
    raw = json.loads(path.read_text()); raw.pop("_note", None)
    ex = check(Extraction.model_validate(raw))
    assert ex.claims, "a trace needs at least one claim"
    for c in ex.claims:
        assert c.span, c.id
        assert c.status == "correct", (c.id, c.status, c.rationale and c.rationale.pivot)
