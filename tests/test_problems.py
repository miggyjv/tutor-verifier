from tutor_verifier.problems import extract_boxed, answers_match, normalize_answer


def test_extract_boxed_handles_nesting():
    assert extract_boxed(r"so $\boxed{\frac{1}{2}}$ and \boxed{x^{2}}") == [r"\frac{1}{2}", "x^{2}"]


def test_frac_without_braces_matches():
    assert normalize_answer(r"\frac 59") == normalize_answer(r"\frac{5}{9}")
    assert answers_match(r"\frac{5}{4}", r"\frac 54") is True
    assert answers_match(r"\frac{5}{4}", r"\frac 53") is False


def test_number_with_units_and_prefix():
    assert answers_match("127", "$127$ books") is True
    assert answers_match(r"\frac{1573}{90}", r"The final answer: $\frac{1573}{90}$") is True
    assert answers_match("3", "4") is False


def test_undecidable_pairs_return_none():
    assert answers_match(r"\dfrac{72\pi}{5}", r"Volume = $\pi\cdot\frac{72}{5}$") is None
    assert answers_match("3", r"$\lim_{x \to 0} f(x)$ = $3$") is None
