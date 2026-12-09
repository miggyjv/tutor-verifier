from controller.head import act, anchor
from experiments.single_call import parse

STUDENT = "Sam has 4 boxes of 3 pens.\nSo Sam has 4 x 3 = 13 pens.\nThe answer is 13."


def test_anchor_exact_and_whitespace_insensitive():
    s = anchor(STUDENT, "So Sam has 4 x 3 = 13 pens.")
    assert STUDENT[s.start:s.end] == "So Sam has 4 x 3 = 13 pens."
    s = anchor(STUDENT, "  So Sam has  4 x 3 =\n13 pens. ")
    assert STUDENT[s.start:s.end] == "So Sam has 4 x 3 = 13 pens."


def test_anchor_falls_back_to_the_closest_sentence_or_none():
    s = anchor(STUDENT, "Sam has 4 x 3 = 13 pens")
    assert "4 x 3 = 13" in STUDENT[s.start:s.end]
    assert anchor(STUDENT, "a sentence the student never wrote at all") is None
    assert anchor(STUDENT, None) is None


def test_head_turns_unanchored_corrections_into_questions():
    assert act(STUDENT, {"action": "CORRECT", "quote": "So Sam has 4 x 3 = 13 pens."})["action"] == "CORRECT"
    assert act(STUDENT, {"action": "CORRECT", "quote": "nothing like this"})["action"] == "CLARIFY"
    assert act(STUDENT, {"action": "confirm"})["action"] == "CONFIRM"
    assert act(STUDENT, {"action": "SHRUG"})["action"] == "CLARIFY"
    assert act(STUDENT, {})["action"] == "CLARIFY"


def test_parse_reads_the_last_json_object():
    assert parse('thinking... {"action": "CORRECT", "quote": "x"}')["action"] == "CORRECT"
    assert parse("no json here") is None
