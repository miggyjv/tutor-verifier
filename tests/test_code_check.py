"""The code side of the code checks: no model calls."""
from tutor_verifier import code_check as cc


def calc(name, expr, value):
    return {"name": name, "orig": name, "expr": expr, "value": value}


SAM = {1: [calc("hours", "4*4", 16)], 2: [calc("earn", "hours*3", 48)], 3: [calc("ans", "earn", 48)]}


def certify(steps, answer, step, calcs, key):
    j, swap = cc.resolve_fix(steps, step, calcs)
    return (j, *cc.certify(steps, answer, j, swap, key)) if j else (None, False, swap)


def test_a_real_one_step_repair_is_certified():
    assert certify(SAM, "ans", 1, [{"name": "hours", "expr": "4*5"}], 60)[:2] == (1, True)


def test_a_repair_that_recomputes_from_scratch_is_rejected():
    j, ok, why = certify(SAM, "ans", 2, [{"name": "earn", "expr": "4*5*3"}], 60)
    assert not ok and "bypasses" in why


def test_a_repair_that_cancels_earlier_work_is_rejected():
    assert not certify(SAM, "ans", 3, [{"name": "ans", "expr": "earn*0+60"}], 60)[1]


def test_a_repair_may_drop_one_use_of_a_result_that_still_feeds_the_answer():
    steps = {3: [calc("doxa", "1", 1)], 5: [calc("sister", "doxa+1", 2)], 6: [calc("t1", "doxa+sister", 3)],
             8: [calc("brother", "sister+1", 3)], 9: [calc("t2", "t1+brother", 6)], 11: [calc("final", "t2+doxa", 7)]}
    assert certify(steps, "final", 11, [{"name": "final", "expr": "t2"}], 6)[:2] == (11, True)


def test_the_repaired_step_is_the_one_that_defines_the_name():
    steps = {2: [calc("days", "300/10", 30)], 3: [dict(calc("days_3", "days", 30), orig="days")],
             4: [dict(calc("days_4", "days", 30), orig="days")]}
    assert certify(steps, "days_4", 4, [{"name": "days", "expr": "(300-50)/10"}], 25)[:2] == (2, True)


def test_replay_finds_a_calculation_slip_and_certifies_it():
    steps = {1: [calc("students", "33*15", 495)], 2: [calc("money", "students*15", 7455)], 3: [calc("answer", "money", 7455)]}
    texts = ["33 classes * 15 students = 495 students.", "495 students * $15 = $7455.", "So Judy makes $7455"]
    student = " ".join(texts)
    rp = cc.replay(steps, "answer", texts, student)
    assert not rp["ok"] and rp["arithmetic"][0][0] == 2
    assert cc.arithmetic_certificate(steps, "answer", rp, student, 7425) == 2
    assert cc.arithmetic_certificate(steps, "answer", rp, student, 9999) is None    # formulas do not give this key


def test_rounding_is_not_a_slip_but_a_wrong_digit_is():
    assert cc.same(4.1666, 4.17) and cc.same(11.67, 12) and cc.same(0.3333, 0.33)
    assert not cc.same(7425, 7455) and not cc.same(33.0, 34)


def test_formulas_only_allow_arithmetic():
    assert cc.parse("40% * (3 + hours)", {"hours"}) is not None
    for bad in ("__import__('os')", "hours.real", "unknown + 1"):
        try:
            cc.parse(bad, {"hours"})
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad!r}")


def test_near_accepts_the_step_its_unit_and_three_steps_after():
    assert cc.near(4, 5, 4) and cc.near(4, 5, 5) and cc.near(4, 5, 8)
    assert not cc.near(4, 5, 9) and not cc.near(4, 5, 3) and not cc.near(4, None, None)


def test_formulas_refuse_runaway_powers_and_very_long_text():
    assert cc.parse("hours ^ 2 + 3**2", {"hours"}) is not None
    for bad in ("9**9**9**9", "2 ^ 99", "hours ^ hours", "2 ** (3)", "((2^9)^9)^9", "1+" * 200 + "1"):
        try:
            cc.parse(bad, {"hours"})
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad[:20]!r}")


def test_powers_cannot_compound_across_formulas():
    steps = {1: [calc("a", "9^10", 0)], 2: [calc("b", "(a^10)^10", 0)], 3: [calc("c", "(b^10)^10", 0)]}
    try:
        cc.run(steps, "c")
    except ValueError as e:
        assert "too large" in str(e)
    else:
        raise AssertionError("ran a formula chain that should have been stopped")
