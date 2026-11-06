from tutor_verifier.data import tutor_bursts, has_math, is_problem_marker, latest_problem_marker


def test_bursts_group_consecutive_tutor_lines():
    gt = [{"turn_number": 200, "role": "TUTOR", "text": "a"}, {"turn_number": 201, "role": "TUTOR", "text": "b"},
          {"turn_number": 202, "role": "STUDENT", "text": "c"}, {"turn_number": 203, "role": "TUTOR", "text": "d"}]
    b = tutor_bursts(gt)
    assert [x.turn_numbers for x in b] == [[200, 201], [203]]
    assert b[0].text == "a\nb" and b[0].index == 0 and b[1].index == 1


def test_math_filter_and_markers():
    assert has_math("seven times three") and has_math("so 21") and not has_math("great job!")
    assert is_problem_marker("[PROBLEM_CHANGE: p1 - x (start)] The screen shows")
    ctx = [{"turn_number": 1, "role": "tutor", "text": "hi"}, {"turn_number": 2, "role": "tutor", "text": "[PROBLEM_CHANGE: p] ..."},
           {"turn_number": 3, "role": "student", "text": "ok"}]
    assert latest_problem_marker(ctx) == (1, "[PROBLEM_CHANGE: p] ...")
    assert latest_problem_marker(ctx[:1]) == (None, None)
