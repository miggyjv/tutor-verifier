from tutor_verifier.v3 import answer_matches, first_pass, second_pass


def test_three_clean_readings_confirm():
    assert first_pass([None, None, None], False)["verdict"] == "NO_ERROR"


def test_one_stray_flag_is_overruled_only_when_the_final_answer_matches_the_key():
    assert first_pass([None, 4, None], True)["verdict"] == "NO_ERROR"
    assert first_pass([None, 4, None], False) is None          # needs two more readings


def test_three_readings_on_the_same_step_correct_it():
    assert first_pass([2, 2, 2], False) == {"verdict": "HAS_ERROR", "first_error_step": 2, "step_confirmed": True,
                                            "confidence": 1.0}


def test_split_or_unreadable_first_readings_ask_for_more():
    assert first_pass([2, 3, 2], False) is None
    assert first_pass([2, "?", 2], False) is None
    assert first_pass([2, 2, None], True) is None


def test_five_readings_correct_at_four_of_five():
    out = second_pass([2, 3, 2, 2, 2])
    assert (out["verdict"], out["first_error_step"], out["step_confirmed"]) == ("HAS_ERROR", 2, True)


def test_five_readings_confirm_at_four_clean():
    assert second_pass([None, 4, None, None, None])["verdict"] == "NO_ERROR"


def test_five_readings_still_split_ask_about_the_most_named_step():
    out = second_pass([2, 3, 2, 3, 2])
    assert (out["verdict"], out["first_error_step"], out["step_confirmed"]) == ("NOT_SURE", 2, False)
    assert second_pass(["?"] * 5)["verdict"] == "NOT_SURE"


def test_answer_matches_compares_final_numbers():
    assert answer_matches(["4 x 5 = 20 hours.", "So Sam earns $60."], "20 * 3 = 60\n60")
    assert not answer_matches(["So Sam earns $23."], "20 * 3 = 60\n60")
    assert not answer_matches(["no numbers here"], "60")
