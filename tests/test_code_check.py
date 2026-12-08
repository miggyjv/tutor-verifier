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


def test_a_repair_that_keeps_earlier_work_in_name_only_is_rejected():
    # earn stays in the formula with a weight too small to show in the answer: the earlier work is still bypassed
    assert not certify(SAM, "ans", 3, [{"name": "ans", "expr": "60 + earn * 0"}], 60)[1]
    j, ok, why = certify(SAM, "ans", 3, [{"name": "ans", "expr": "59.999 + earn / 48000"}], "60.00")
    assert not ok and "bypasses" in why
    assert not certify(SAM, "ans", 3, [{"name": "ans", "expr": "59.999 + earn / 48000"}], 60)[1]   # lands exactly on 60
    # a real repair may shrink an earlier result's weight a lot (x 100 instead of / 100) and still counts
    pct = {1: [calc("rate", "2+3", 5)], 2: [calc("tax", "rate*100*40", 20000)], 3: [calc("ans", "tax", 20000)]}
    assert certify(pct, "ans", 2, [{"name": "tax", "expr": "rate/100*40"}], 2)[:2] == (2, True)


def test_a_repair_must_reach_the_key_exactly():
    assert not certify(SAM, "ans", 1, [{"name": "hours", "expr": "4*5 + 0.001"}], 60)[1]
    cents = {1: [calc("price", "1+1", 2)], 2: [calc("ans", "price*0.03", 0.06)]}
    assert not certify(cents, "ans", 2, [{"name": "ans", "expr": "price*0.03 - 0.005"}], "0.05")[1]   # 0.055 is not 0.05
    assert certify(cents, "ans", 2, [{"name": "ans", "expr": "price*0.025"}], "0.05")[:2] == (2, True)


def test_numbers_keep_their_sign_and_fractions():
    assert cc.last_number("so the balance is -15") == -15 and cc.last_number("300 - 50") == 50
    assert cc.last_number("10-6") == 6 and cc.last_number("the answer is 3/4") == cc.Fraction(3, 4)
    assert cc.last_number("\\frac{3}{4}") == cc.Fraction(3, 4)
    assert not cc.same_answer(cc.last_written("0.05"), cc.last_written("0.06"))
    assert cc.same_answer(cc.Fraction(25, 6), cc.last_written("4.17"))
    assert not cc.same_answer(cc.Fraction(25, 6), cc.last_written("4"))


def test_same_value_from_two_different_quantities_is_not_linked():
    prog = {"steps": [{"step": 1, "calcs": [{"name": "cats", "expr": "2*3", "value": 6}]},
                      {"step": 2, "calcs": [{"name": "dogs", "expr": "8-2", "value": 6}]},
                      {"step": 3, "calcs": [{"name": "legs", "expr": "6*4", "value": 24}]}], "answer": "legs"}
    steps, answer, _ = cc.normalize(prog, 4, "2 3 8 4", ["2*3=6 cats", "8-2=6 dogs", "6*4=24 legs", "So 6."], "24")
    assert steps[3][0]["expr"] == "6*4"            # which 6? not for the code to guess
    assert steps[4] == []                          # and no made-up restatement either
    one = {"steps": [{"step": 1, "calcs": [{"name": "cats", "expr": "2*3", "value": 6}]},
                     {"step": 2, "calcs": [{"name": "again", "expr": "cats", "value": 6}]},
                     {"step": 3, "calcs": [{"name": "legs", "expr": "6*4", "value": 24}]}], "answer": "legs"}
    steps, _, _ = cc.normalize(one, 3, "2 3 4", ["2*3=6 cats", "so 6 cats", "6*4=24 legs"], "24")
    assert steps[3][0]["expr"].split() == ["again", "*4"]      # one quantity restated: safe to link


def test_division_by_zero_is_a_problem_with_that_formula_not_a_crash():
    steps = {1: [calc("left", "5-5", 0)], 2: [calc("each", "10/left", 2)], 3: [calc("ans", "each", 2)]}
    texts = ["5 - 5 = 0 left", "10 / 0 = 2 each", "So 2."]
    rp = cc.replay(steps, "ans", texts, " ".join(texts))
    assert rp["problems"] and rp["problems"][0][0] == 2 and not rp["ok"]


def test_digits_inside_a_name_are_not_numbers():
    assert cc.literal_numbers("day12_total * 3 + 1,000") == {3, 1000}


def test_code_check_never_raises_and_never_backs_on_a_bad_reply(monkeypatch):
    for boom in (lambda *a, **k: (_ for _ in ()).throw(KeyError("choices")),
                 lambda *a, **k: ({"steps": "nonsense", "answer": 3}, 0.001),
                 lambda *a, **k: ({"steps": [{"step": 1, "calcs": [{"expr": "1/0"}]}]}, 0.001)):
        monkeypatch.setattr(cc, "translate", boom)
        monkeypatch.setattr(cc, "propose_fix", lambda *a, **k: ({"step": 1, "calcs": []}, 0.0))
        out = cc.code_check("p", "60", ["4 x 4 = 16", "16 x 3 = 48"], 1)
        assert out["backed"] is False


def test_code_check_stops_at_its_time_budget(monkeypatch):
    seen = {}

    def post(url, headers, json, timeout):
        seen["timeout"] = timeout
        raise cc.httpx.ReadTimeout("slow")

    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    monkeypatch.setattr(cc.httpx, "post", post)
    monkeypatch.setattr(cc.time, "sleep", lambda s: None)
    out = cc.code_check("p", "60", ["4 x 4 = 16"], 1, budget_s=5)
    assert out["backed"] is False and seen["timeout"] <= 5 and "RuntimeError" in out["note"]
    out = cc.code_check("p", "60", ["4 x 4 = 16"], 1, budget_s=0)
    assert out["backed"] is False and "ran out of time" in out["note"]


def test_a_reply_that_is_not_a_json_object_is_refused(monkeypatch):
    class R:
        def json(self):
            return {"choices": [{"message": {"content": "[1, 2]"}}], "usage": {"cost": 0.001}}

    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    monkeypatch.setattr(cc.httpx, "post", lambda *a, **k: R())
    monkeypatch.setattr(cc.time, "sleep", lambda s: None)
    try:
        cc.call("m", "s", "u", {})
    except RuntimeError as e:
        assert "not a JSON object" in str(e)
    else:
        raise AssertionError("accepted a list")
