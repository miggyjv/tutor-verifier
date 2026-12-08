from tutor_verifier import v4
from tutor_verifier.v4 import one_reading, same_stage_step, stages, verify_v4


def test_one_clean_reading_confirms_only_when_the_final_answer_matches_the_key():
    assert one_reading(None, None, True, 4)["verdict"] == "NO_ERROR"
    assert one_reading(None, None, False, 4) is None


def test_one_reading_corrects_only_when_the_number_check_names_the_same_step_and_the_answers_differ():
    out = one_reading(2, 2, False, 4)
    assert (out["verdict"], out["first_error_step"], out["step_confirmed"]) == ("HAS_ERROR", 2, True)
    assert one_reading(2, 3, False, 4) is None          # the number check names another step
    assert one_reading(2, None, False, 4) is None       # the number check names nothing
    assert one_reading(2, 2, True, 4) is None           # the final answer equals the key's: do not trust one reading
    assert one_reading("?", None, True, 4) is None      # unreadable reply
    assert one_reading(9, 9, False, 4) is None          # a step the solution does not have


def test_stages_join_a_line_ending_in_a_colon_with_the_next_line():
    assert stages(["Cost of the pens:", "3 x 2 = 6.", "So the total is 6 + 4 = 10."]) == [0, 0, 1]


def test_stages_follow_the_writers_markers_when_there_are_at_least_two():
    steps = ["Let's work it out.", "First, find the pens.", "3 x 2 = 6.", "Next, add the book.", "6 + 4 = 10."]
    assert stages(steps) == [0, 1, 1, 2, 2]
    assert stages(["First, 3 x 2 = 6.", "6 + 4 = 10.", "The answer is 10."]) == [0, 1, 2]     # one marker: ignored


def test_same_stage_step_needs_most_readings_on_one_step_and_the_rest_in_its_stage():
    stage = [0, 1, 1, 2, 2]
    assert same_stage_step([2, 3, 2], stage, 2, 3) == 2
    assert same_stage_step([2, 4, 2], stage, 2, 3) is None           # step 4 is another stage
    assert same_stage_step([2, 3, None], stage, 2, 3) is None
    assert same_stage_step([3, 2, 3, 2, 3], stage, 3, 4) == 3
    assert same_stage_step([3, 2, 4, 2, 3], stage, 3, 4) is None     # no step named three times
    assert same_stage_step([2, 3, 2, 3, 9], stage, 3, 4) is None


def _stub(monkeypatch, votes):
    """Make the readings come out as `votes`, in order, and record how many were asked for."""
    left, asked = list(votes), []

    def fake(n, *args):
        asked.append(n)
        return [(left.pop(0), {"cost_usd": 0.001}, "reply") for _ in range(n)]
    monkeypatch.setattr(v4, "_readings", fake)
    return asked


PROBLEM = "Sam works 4 days for 5 hours a day at $3 an hour. How much does Sam earn?"
KEY = "4 * 5 = 20 hours\n20 * 3 = 60\n60"


def test_verify_v4_stops_after_one_reading_when_clean_and_the_answer_matches(monkeypatch):
    asked = _stub(monkeypatch, [None])
    out = verify_v4(PROBLEM, KEY, ["4 x 5 = 20 hours.", "20 x 3 = 60, so Sam earns $60."])
    assert asked == [1] and (out["verdict"], out["readings"], out["backing"]) == ("NO_ERROR", 1, None)


def test_verify_v4_stops_after_one_reading_when_the_number_check_names_the_same_step(monkeypatch):
    asked = _stub(monkeypatch, [1])
    out = verify_v4(PROBLEM, KEY, ["4 x 5 = 25 hours.", "25 x 3 = 75, so Sam earns $75."])
    assert asked == [1]
    assert (out["verdict"], out["first_error_step"], out["step_confirmed"], out["backing"]) == ("HAS_ERROR", 1, True, "number check")


def test_verify_v4_goes_on_like_v3_when_code_does_not_agree_with_the_first_reading(monkeypatch):
    asked = _stub(monkeypatch, [2, 2, 2])       # the number check names step 1, the readings name step 2
    out = verify_v4(PROBLEM, KEY, ["4 x 5 = 25 hours.", "25 x 3 = 75, so Sam earns $75."])
    assert asked == [1, 2] and out["readings"] == 3
    assert (out["verdict"], out["first_error_step"], out["backing"]) == ("HAS_ERROR", 2, "model only")


def test_verify_v4_counts_readings_in_the_same_stage_as_agreeing(monkeypatch):
    asked = _stub(monkeypatch, [3, 2, 3])
    steps = ["First, the hours.", "The hours worked:", "4 x 5 = 20 hours.", "Next, the pay.", "20 x 3 = 60, so Sam earns $60."]
    out = verify_v4(PROBLEM, KEY, steps)
    assert asked == [1, 2]
    assert (out["verdict"], out["first_error_step"], out["step_confirmed"], out["backing"]) == ("HAS_ERROR", 3, True, "same stage")


def test_verify_v4_still_asks_when_five_readings_split_across_stages(monkeypatch):
    asked = _stub(monkeypatch, [1, 2, 1, 2, 1])
    out = verify_v4(PROBLEM, KEY, ["4 x 5 = 20 hours.", "20 x 3 = 60, so Sam earns $60."])
    assert asked == [1, 2, 2] and (out["verdict"], out["step_confirmed"], out["readings"]) == ("NOT_SURE", False, 5)
