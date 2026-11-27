from tutor_verifier.answer_key_judge import build_prompt, decide, number_check_step, parse_reply


def test_parse_reply_reads_the_json_line():
    assert parse_reply('Step 1: OK\nStep 2: WRONG - halves first\n{"first_error_step": 2}', 4) == 2
    assert parse_reply('Step 1: OK\n{"first_error_step": null}', 4) is None


def test_parse_reply_falls_back_to_first_wrong_line_when_cut_off():
    assert parse_reply("Step 1: OK\nStep 2: WRONG - because\nand then a long argument with no ending", 4) == 2


def test_parse_reply_rejects_steps_that_do_not_exist():
    assert parse_reply('{"first_error_step": 9}', 4) == "?"
    assert parse_reply("no verdict here", 4) == "?"


def test_decide_no_error_needs_four_of_five():
    assert decide([None] * 5, None)["verdict"] == "NO_ERROR"
    assert decide([None, None, None, 2, 2], 2)["verdict"] == "NOT_SURE"


def test_decide_confirms_a_step_only_with_full_agreement_and_the_number_check():
    assert decide([3] * 5, 3)["step_confirmed"] is True
    assert decide([3] * 5, 2)["step_confirmed"] is False
    assert decide([3, 3, 3, 3, 2], 3) == {"verdict": "HAS_ERROR", "first_error_step": 3, "step_confirmed": False,
                                          "confidence": 1.0}


def test_decide_unreadable_replies_are_not_sure():
    assert decide(["?"] * 5, None)["verdict"] == "NOT_SURE"


def test_number_check_names_the_first_step_off_the_answer_key():
    problem = "Tanya has 10 red erasers. Blue is three less than one-half as many. How many blue?"
    key = "10 / 2 = 5\n5 - 3 = 2\n 2"
    assert number_check_step(problem, key, ["Tanya has 10 red erasers.", "Blue is 10 - 3 = 7."]) == 2
    assert number_check_step(problem, key, ["Half of 10 is 10 / 2 = 5.", "So blue is 5 - 3 = 2."]) is None


def test_prompt_without_key_leaves_the_key_out():
    system, user = build_prompt("P", "SECRET KEY TEXT", ["a", "b"], "nokey")
    assert "SECRET KEY TEXT" not in user and "answer key" not in system.lower()
    assert "SECRET KEY TEXT" in build_prompt("P", "SECRET KEY TEXT", ["a", "b"], "key")[1]
