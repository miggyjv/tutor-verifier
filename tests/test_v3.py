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


def test_answer_matches_keeps_signs_fractions_and_small_decimals_apart():
    assert not answer_matches(["So the change is = -15"], "#### 15")
    assert not answer_matches(["The share is 1/4."], "The share is 3/4")
    assert not answer_matches(["The rate is 0.05."], "0.06")
    assert not answer_matches(["So about 12."], "11.67")
    assert answer_matches(["The share is 0.75."], "\\boxed{\\frac{3}{4}}")
    assert answer_matches(["That is $60.00."], "60") and answer_matches(["x = 4.17"], "25/6")


def test_answer_matches_reads_the_answer_not_a_trailing_number():
    key = "180 - 45 = 135\n#### 135"
    assert answer_matches(["It needs 180 - 45 = 135 minutes to reach 100% charge."], key)
    assert not answer_matches(["It needs 180 - 80 = 100 minutes, not the 135 I first wrote."], key)
    assert not answer_matches(["He has 15 apples, 5 more than the 135 he wanted."], key)     # no clear answer
    assert not answer_matches(["x = 270 / 2"], key)                                          # not worked out
    assert answer_matches(["So \\boxed{135} minutes (45 fewer than 180)."], key)


# ---- verify_v3 end to end, with the model calls replaced

def fake(monkeypatch, votes, number_check=None, backed=False):
    import itertools, threading
    from tutor_verifier import v3
    it, lock, calls = itertools.count(), threading.Lock(), {"code_check": 0}

    def read_once(problem, key, steps, model, variant, temperature):
        with lock:
            v = votes[next(it)]
        return v, {"cost_usd": 0.001, "latency_s": 0.5}, f"Step {v}: WRONG - bad sum" if v else "all fine"

    def code_check(problem, key, steps, top, why=""):
        calls["code_check"] += 1
        assert why == "bad sum"
        return {"backed": backed, "cost_usd": 0.01, "note": None}

    monkeypatch.setattr(v3, "read_once", read_once)
    monkeypatch.setattr(v3, "code_check", code_check)
    monkeypatch.setattr(v3, "number_check_step", lambda *a: number_check)
    monkeypatch.setattr(v3, "evidence_lines", lambda item: [])
    return calls


STEPS = ["4 x 5 = 20 hours.", "20 + 3 = 23", "So Sam earns $23."]


def test_verify_v3_labels_a_correction_by_what_backs_it(monkeypatch):
    from tutor_verifier.v3 import verify_v3
    fake(monkeypatch, [2, 2, 2], number_check=2)
    out = verify_v3("p", "60", STEPS, tag=True)
    assert (out["verdict"], out["backing"], out["extra_readings"], out["code_check"]) == ("HAS_ERROR", "number check", False, None)
    assert abs(out["cost_usd"] - 0.003) < 1e-12

    calls = fake(monkeypatch, [2, 2, 2], number_check=3, backed=True)
    out = verify_v3("p", "60", STEPS, tag=True)
    assert out["backing"] == "tested repair or slip" and calls["code_check"] == 1
    assert abs(out["cost_usd"] - 0.013) < 1e-12                 # the code check's cost is counted

    fake(monkeypatch, [2, 2, 2], number_check=None, backed=False)
    assert verify_v3("p", "60", STEPS, tag=True)["backing"] == "model only"


def test_verify_v3_does_not_pay_for_the_code_check_unless_asked(monkeypatch):
    from tutor_verifier.v3 import verify_v3
    calls = fake(monkeypatch, [2, 2, 2], number_check=None, backed=True)
    out = verify_v3("p", "60", STEPS)
    assert out["backing"] == "model only" and calls["code_check"] == 0 and abs(out["cost_usd"] - 0.003) < 1e-12


def test_verify_v3_takes_two_more_readings_when_the_first_three_split(monkeypatch):
    from tutor_verifier.v3 import verify_v3
    calls = fake(monkeypatch, [2, 3, 2, 2, 2], number_check=2)
    out = verify_v3("p", "60", STEPS, tag=True)
    assert (out["verdict"], out["first_error_step"], out["backing"]) == ("HAS_ERROR", 2, "4 of 5 readings")
    assert out["extra_readings"] and len(out["votes"]) == 5 and calls["code_check"] == 0
    assert abs(out["cost_usd"] - 0.005) < 1e-12 and out["latency_s"] >= 0

    fake(monkeypatch, [None, 2, None, 3, 2])
    out = verify_v3("p", "60", STEPS)
    assert (out["verdict"], out["step_confirmed"], out["backing"]) == ("NOT_SURE", False, None)


def test_verify_v3_confirms_on_two_clean_readings_only_with_a_matching_answer(monkeypatch):
    from tutor_verifier.v3 import verify_v3
    fake(monkeypatch, [None, 2, None])
    good = ["4 x 5 = 20 hours.", "20 x 3 = 60", "So Sam earns $60."]
    out = verify_v3("p", "60", good)
    assert out["verdict"] == "NO_ERROR" and not out["extra_readings"] and out["backing"] is None
    fake(monkeypatch, [None, 2, None, None, None])
    out = verify_v3("p", "60", STEPS)                            # final answer 23, key 60: ask for more readings
    assert out["verdict"] == "NO_ERROR" and out["extra_readings"]
