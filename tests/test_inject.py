import random
from tutor_verifier.schema import Claim, Formal
from tutor_verifier.numwords import words_to_int, int_to_words, find_number
from tutor_verifier.inject import inject, ERROR_TYPES
from tutor_verifier.counterfactual import revert, perturb_uncited


def F(l, r):
    return Formal(lhs=l, rel="=", rhs=r)


def test_numwords_roundtrip():
    for n in [0, 7, 13, 21, 90, 105, 213, 1000, 2880, 15042]:
        assert words_to_int(int_to_words(n)) == n
    assert words_to_int("two hundred and thirteen") == 213
    assert words_to_int("twenty-one") == 21
    assert find_number("No, it's two hundred thirteen, David.", 213) == (9, 29)
    assert find_number("so that's 21!", 21) == (10, 12)


TEXT = "You're close! 71 times 3 is 213. Then 213 plus 10 gives 223, so the answer is 223."
CLAIMS = [
    Claim(id="c1", span="71 times 3 is 213", kind="step", formal=F("71*3", "213")),
    Claim(id="c2", span="213 plus 10 gives 223", kind="step", formal=F("213 + 10", "223"), depends_on=["c1"]),
    Claim(id="c3", span="the answer is 223", kind="conclusion", formal=F("223", "223"), depends_on=["c2"]),
]


def test_arith_result_changes_exactly_one_number():
    r = inject(TEXT, CLAIMS, "arith_result", random.Random(0))
    assert r and r.modified_text != TEXT
    assert r.correct_value != r.injected_value
    assert r.modified_span in r.modified_text and r.original_span not in r.modified_text or r.original_span.count(r.correct_value) > 1
    assert revert(r) == TEXT


def test_arith_result_on_words():
    text = "No, it's two hundred thirteen, David. Seventy-one times three."
    claims = [Claim(id="c1", span="it's two hundred thirteen", kind="endorsement", formal=F("71*3", "213"))]
    r = inject(text, claims, "arith_result", random.Random(1))
    assert r and "two hundred thirteen" not in r.modified_text and words_to_int(r.modified_span.split("it's ")[1]) == int(r.injected_value)


def test_wrong_op_keeps_result():
    r = inject(TEXT, CLAIMS, "wrong_op", random.Random(0))
    assert r and ("213" in r.modified_text and "223" in r.modified_text)
    assert r.correct_value in ("times", "plus")


def test_structural_types_respect_kind():
    good_bad = inject(TEXT, CLAIMS, "good_steps_bad_end", random.Random(0))
    assert good_bad and good_bad.claim_id == "c3"
    bad_good = inject(TEXT, CLAIMS, "bad_step_good_end", random.Random(0))
    assert bad_good and bad_good.claim_id in ("c1", "c2")
    assert "the answer is 223" in bad_good.modified_text  # conclusion untouched


def test_inapplicable_types_return_none():
    assert inject(TEXT, CLAIMS, "sign", random.Random(0)) is None
    assert inject(TEXT, CLAIMS, "fraction_simplify", random.Random(0)) is None


def test_fraction_and_off_by_one_and_sign():
    t = "So 6/8 simplifies to 3/4, and 3/8 is the third tick mark, and negative 3 plus 5 is 2."
    cl = [Claim(id="c1", span="6/8 simplifies to 3/4", kind="step", formal=F("6/8", "3/4")),
          Claim(id="c2", span="3/8 is the third tick mark", kind="step", formal=F("3", "3")),
          Claim(id="c3", span="negative 3 plus 5 is 2", kind="step", formal=F("-3 + 5", "2"))]
    f = inject(t, cl, "fraction_simplify", random.Random(0)); assert f and f.claim_id == "c1" and "3/4" not in f.modified_span
    o = inject(t, [cl[1]], "off_by_one", random.Random(0)); assert o and "fourth" in o.modified_text
    o2 = inject(t, [cl[2]], "off_by_one", random.Random(0)); assert o2 and o2.injected_value in ("1", "3")
    s = inject(t, cl, "sign", random.Random(0)); assert s and "negative" not in s.modified_text


def test_perturb_uncited_avoids_flagged_chain():
    text = "71 times 3 is 213. Also, you solved 5 problems today!"
    claims = [Claim(id="c1", span="71 times 3 is 213", kind="step", formal=F("71*3", "213"))]
    out = perturb_uncited(text, claims, "c1", random.Random(0))
    assert out and out[1] == "5" and "71 times 3 is 213" in out[0]
    assert perturb_uncited("71 times 3 is 213.", claims, "c1", random.Random(0)) is None


def test_all_types_registered():
    assert set(ERROR_TYPES) == {"arith_result", "sign", "wrong_op", "off_by_one", "fraction_simplify", "bad_step_good_end", "good_steps_bad_end"}


def test_wrong_op_skips_non_arithmetic_times():
    import random
    from tutor_verifier.schema import Claim, Formal
    from tutor_verifier.inject import inject_wrong_op
    c = Claim(id="c1", span="we moved the decimal 5 times, so 5 - 2 = 3", kind="step", formal=Formal(lhs="5 - 2", rel="=", rhs="3"))
    r = inject_wrong_op(c.span, c, random.Random(0))
    assert r is not None and "times" in r.modified_text  # the "-" got swapped, never "times"


def test_arith_result_swaps_last_occurrence():
    import random
    from tutor_verifier.schema import Claim, Formal
    from tutor_verifier.inject import inject_arith_result
    c = Claim(id="c1", span="Divide both sides by 4 -> x = 4", kind="step", formal=Formal(lhs="x", rel="=", rhs="4"))
    r = inject_arith_result(c.span, c, random.Random(0))
    assert r.modified_text.startswith("Divide both sides by 4 -> x = ")
    assert not r.modified_text.endswith("= 4")


def test_arith_result_skips_inequalities():
    import random
    from tutor_verifier.schema import Claim, Formal
    from tutor_verifier.inject import inject_arith_result
    c = Claim(id="c1", span="left side of 0", kind="step", formal=Formal(lhs="-1/4", rel="<", rhs="0"))
    assert inject_arith_result(c.span, c, random.Random(0)) is None
