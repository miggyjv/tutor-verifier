from tutor_verifier.schema import Extraction, Board, Quantity, Claim, Formal, Unresolved
from tutor_verifier.check import check


def ex(claims, quantities=()):
    return Extraction(case_id="t", board=Board(quantities=list(quantities)), claims=claims)


def F(l, r, rel="="):
    return Formal(lhs=l, rel=rel, rhs=r)


def test_correct_arithmetic():
    e = check(ex([Claim(id="c1", span="7 times 3 is 21", kind="step", formal=F("7*3", "21"))]))
    assert e.claims[0].status == "correct"


def test_incorrect_with_pivot():
    e = check(ex([Claim(id="c1", span="71 times 3 is 243", kind="step", formal=F("71*3", "243"))]))
    c = e.claims[0]
    assert c.status == "incorrect"
    assert c.rationale.computed == "213" and "213" in c.rationale.pivot


def test_follows_from_error_chain():
    e = check(ex([
        Claim(id="c1", span="473 over 1000 is 0.437", kind="step", formal=F("473/1000", "0.437")),
        Claim(id="c2", span="1.8 plus that is 2.237", kind="conclusion", formal=F("1.8 + 473/1000", "2.237"), depends_on=["c1"]),
    ]))
    assert e.claims[0].status == "incorrect"
    assert e.claims[1].status == "follows_from_error"
    assert e.claims[1].rationale.because_of == "c1"


def test_new_error_after_correct_step_is_incorrect():
    e = check(ex([
        Claim(id="c1", span="", kind="step", formal=F("473/1000", "0.473")),
        Claim(id="c2", span="", kind="conclusion", formal=F("1.8 + 473/1000", "2.373"), depends_on=["c1"]),
    ]))
    assert [c.status for c in e.claims] == ["correct", "incorrect"]


def test_board_quantity_substitution_and_endorsement():
    q = Quantity(id="q1", name="student_answer", value="21", source="student_said")
    e = check(ex([Claim(id="c1", span="Yes, 21!", kind="endorsement", formal=F("student_answer", "7*3"), depends_on=["q1"])], [q]))
    assert e.claims[0].status == "correct"


def test_approximate_to_stated_precision():
    ok = check(ex([Claim(id="c1", span="about 0.33", kind="step", formal=F("1/3", "0.33"), approximate=True)]))
    bad = check(ex([Claim(id="c1", span="about 0.35", kind="step", formal=F("1/3", "0.35"), approximate=True)]))
    exact = check(ex([Claim(id="c1", span="is 0.33", kind="step", formal=F("1/3", "0.33"))]))
    assert ok.claims[0].status == "correct"
    assert bad.claims[0].status == "incorrect"
    assert exact.claims[0].status == "incorrect"


def test_solve_variable_from_dependency():
    e = check(ex([
        Claim(id="c1", span="2x + 3 = 13", kind="given", formal=F("2*x + 3", "13")),
        Claim(id="c2", span="so x is 5", kind="conclusion", formal=F("x", "5"), depends_on=["c1"]),
    ]))
    assert e.claims[1].status == "correct"


def test_mod_and_inequality():
    e = check(ex([
        Claim(id="c1", span="remainder 2", kind="step", formal=F("17 mod 5", "2")),
        Claim(id="c2", span="473 is less than 1000", kind="step", formal=F("473", "1000", "<")),
        Claim(id="c3", span="1.5 is less than 1", kind="step", formal=F("1.5", "1", "<")),
    ]))
    assert [c.status for c in e.claims] == ["correct", "correct", "incorrect"]


def test_unresolved_passthrough_and_missing_dep():
    e = check(ex([
        Claim(id="c1", span="that one is right", kind="endorsement", formal=None,
              unresolved=Unresolved(reason="missing_referent", missing="'that one' has no antecedent")),
        Claim(id="c2", span="", kind="step", formal=F("y + 1", "4"), depends_on=["q9"]),
        Claim(id="c3", span="", kind="step", formal=F("z", "4")),
    ]))
    assert [c.status for c in e.claims] == ["unresolved", "unresolved", "unresolved"]


def test_method_not_checked():
    e = check(ex([Claim(id="c1", span="find a common denominator", kind="method")]))
    assert e.claims[0].status is None


def test_unparseable():
    e = check(ex([Claim(id="c1", span="", kind="step", formal=F("7 ** ", "21"))]))
    assert e.claims[0].status == "unresolved" and e.claims[0].unresolved.reason == "unparseable"


def test_inequality_dependency_is_not_substituted():
    # Regression: dev run marked "-1/4 < 0" incorrect because the dep "-1/4 < 0" was substituted as -1/4 -> 0.
    e = check(ex([
        Claim(id="c1", span="", kind="step", formal=F("-1/4", "0", "<")),
        Claim(id="c2", span="", kind="step", formal=F("-1/4", "0", "<"), depends_on=["c1"]),
    ]))
    assert [c.status for c in e.claims] == ["correct", "correct"]


def test_equation_valued_board_quantity():
    q = Quantity(id="q1", name="equation", value="4*x + 3 = 19", source="enrichment")
    e = check(ex([
        Claim(id="c1", span="4 is correct", kind="endorsement", formal=F("x", "4"), depends_on=["q1"]),
        Claim(id="c2", span="4x = 16", kind="step", formal=F("4*x", "16"), depends_on=["q1"]),
        Claim(id="c3", span="x = 4", kind="step", formal=F("x", "4"), depends_on=["c2"]),
        Claim(id="c4", span="4x = 15", kind="step", formal=F("4*x", "15"), depends_on=["q1"]),
    ], [q]))
    assert [c.status for c in e.claims] == ["correct", "correct", "correct", "incorrect"]


def test_definition_then_use():
    e = check(ex([
        Claim(id="c1", span="6 + 8 - 9 equals the box", kind="step", formal=F("6 + 8 - 9", "b")),
        Claim(id="c2", span="the box is 5", kind="step", formal=F("b", "5"), depends_on=["c1"]),
        Claim(id="c3", span="the box is 6", kind="step", formal=F("b", "6"), depends_on=["c1"]),
    ]))
    assert [c.status for c in e.claims] == ["correct", "correct", "incorrect"]
    assert "defines b = 5" in e.claims[0].rationale.pivot


def test_bare_symbol_equals_number_stays_unresolved_and_names_missing_dependency():
    q = Quantity(id="q1", name="equation", value="4*x + 3 = 19", source="enrichment")
    e = check(ex([Claim(id="c1", span="x = 4", kind="step", formal=F("x", "4"))], [q]))
    assert e.claims[0].status == "unresolved"
    assert "q1" in e.claims[0].unresolved.missing
    e = check(ex([Claim(id="c1", span="A is 184", kind="conclusion", formal=F("A", "184"))]))
    assert e.claims[0].status == "unresolved"


def test_renamed_single_symbol_dependency_is_aliased():
    q = Quantity(id="q3", name="eaten_cupcakes", value="9", source="problem_text")
    e = check(ex([
        Claim(id="c4", span="the nine that got eaten", kind="step", formal=F("eaten", "9"), depends_on=["q3"]),
        Claim(id="c5", span="", kind="step", formal=F("eaten", "10"), depends_on=["q3"]),
    ], [q]))
    assert [c.status for c in e.claims] == ["correct", "incorrect"]
    assert "read as eaten_cupcakes" in e.claims[0].rationale.pivot
    # No shared word between the names: not an alias, stays unresolved (dev run false positive "moves = 5").
    q2 = Quantity(id="q9", name="final_result", value="726000", source="tutor_said")
    e = check(ex([Claim(id="c1", span="move it 5 times", kind="given", formal=F("moves", "5"), depends_on=["q9"])], [q2]))
    assert e.claims[0].status != "incorrect"


def test_endorsement_of_unknown_student_value_is_unresolved_not_definition():
    e = check(ex([Claim(id="c1", span="that matches C", kind="endorsement", formal=F("student_answer", "6 + 8 - 9"))]))
    assert e.claims[0].status == "unresolved"


def test_symbol_bound_to_board_quantity_by_exact_name():
    q = Quantity(id="q2", name="student_answer", value="5", source="student_said")
    e = check(ex([Claim(id="c1", span="Yes!", kind="endorsement", formal=F("student_answer", "6 + 8 - 9"))], [q]))
    assert e.claims[0].status == "correct" and "by name" in e.claims[0].rationale.pivot


def test_definition_survives_dependency_substitution():
    e = check(ex([
        Claim(id="c1", span="240 minus 56 is 184", kind="step", formal=F("240 - 56", "184")),
        Claim(id="c2", span="the area is 184", kind="conclusion", formal=F("area", "240 - 56"), depends_on=["c1"]),
        Claim(id="c3", span="so 184 square meters", kind="conclusion", formal=F("area", "184"), depends_on=["c2"]),
    ]))
    assert [c.status for c in e.claims] == ["correct", "correct", "correct"]


def test_solve_from_dependency_before_name_binding():
    # Dev injection: endorsement said y = 47 (wrong); the step "14y = 518" depends only on the equation and is right.
    q = Quantity(id="q1", name="equation", value="14*y - 19 = 499", source="enrichment")
    e = check(ex([
        Claim(id="c1", span="y = 47 is correct", kind="endorsement", formal=F("y", "47"), depends_on=["q1"]),
        Claim(id="c2", span="14y - 19 = 499", kind="given", formal=F("14*y - 19", "499"), depends_on=["q1"]),
        Claim(id="c3", span="14y = 518", kind="step", formal=F("14*y", "518"), depends_on=["c2"]),
        Claim(id="c4", span="y = 37", kind="conclusion", formal=F("y", "518/14"), depends_on=["c3"]),
    ], [q]))
    assert [c.status for c in e.claims] == ["incorrect", "correct", "correct", "correct"]


def test_literally_true_claim_contradicting_wrong_step_is_correct():
    e = check(ex([
        Claim(id="c1", span="0.17 x 100 = 18", kind="step", formal=F("0.17*100", "18")),
        Claim(id="c2", span="we write 17%", kind="conclusion", formal=F("0.17*100", "17"), depends_on=["c1"]),
    ]))
    assert [c.status for c in e.claims] == ["incorrect", "correct"]
    assert "contradicts" in e.claims[1].rationale.pivot
    # ...but a claim that is only true with the wrong stated value is still follows_from_error
    e = check(ex([
        Claim(id="c1", span="", kind="step", formal=F("6 + 8", "15")),
        Claim(id="c2", span="", kind="step", formal=F("6 + 8 - 9", "6"), depends_on=["c1"]),
    ]))
    assert [c.status for c in e.claims] == ["incorrect", "follows_from_error"]


def test_tuple_and_flat_hypothesis_do_not_crash():
    e = check(ex([Claim(id="c1", span="", kind="step", formal=F("0, 2, 4, 6, 8", "0, 2, 4, 6, 8"))]))
    assert e.claims[0].status == "unresolved" and e.claims[0].unresolved.reason == "unparseable"
    from tutor_verifier.schema import Hypothesis
    h = Hypothesis.model_validate({"lhs": "-1/4", "rel": "<", "rhs": "0", "reading": "left of 0"})
    assert h.formal.rel == "<" and h.reading == "left of 0"


def test_given_introduces_fresh_variable_even_if_name_seen_before():
    # Dev injection false positive: "Let's try 5x + 2 = 17" was flagged because x was bound to the previous problem's 4.
    e = check(ex([
        Claim(id="c1", span="x = 4", kind="conclusion", formal=F("x", "4")),
        Claim(id="c2", span="5x + 2 = 17", kind="given", formal=F("5*x + 2", "17")),
    ]))
    assert e.claims[1].status == "correct"


def test_numeric_claim_ignores_unusable_dependency():
    q = Quantity(id="q2", name="list_2", value="13 24 38", source="enrichment")
    e = check(ex([Claim(id="c1", span="13 ends in 2", kind="step", formal=F("13 mod 10", "2"), depends_on=["q2"])], [q]))
    assert e.claims[0].status == "incorrect"


# --- student-solution mode: symbolic steps -------------------------------------------------------

def test_algebraic_identity_with_free_variable_is_correct():
    e = check(ex([Claim(id="c1", span="", kind="step", formal=F("(3*x+10)+(x+12)", "4*x+22"))]))
    assert e.claims[0].status == "correct"
    assert "every value" in e.claims[0].rationale.pivot


def test_false_identity_with_constant_gap_is_incorrect():
    e = check(ex([Claim(id="c1", span="", kind="step", formal=F("(3*x+10)+(x+12)", "4*x+20"))]))
    assert e.claims[0].status == "incorrect"
    assert "differ by 2" in e.claims[0].rationale.pivot


def test_equation_chain_solved_from_given():
    e = check(ex([
        Claim(id="c1", span="", kind="given", formal=F("2*((3*x+10)+(x+12))", "76")),
        Claim(id="c2", span="", kind="step", formal=F("(3*x+10)+(x+12)", "4*x+22")),
        Claim(id="c3", span="", kind="step", formal=F("2*(4*x+22)", "76"), depends_on=["c1", "c2"]),
        Claim(id="c4", span="", kind="step", formal=F("4*x+22", "38"), depends_on=["c3"]),
        Claim(id="c5", span="", kind="step", formal=F("x", "4"), depends_on=["c4"]),
        Claim(id="c6", span="", kind="step", formal=F("x", "5"), depends_on=["c4"]),
    ]))
    assert [c.status for c in e.claims] == ["correct"] * 5 + ["incorrect"]


def test_two_unknowns_solved_from_two_dependency_equations():
    e = check(ex([
        Claim(id="c1", span="", kind="given", formal=F("8*f + 2*g", "932")),
        Claim(id="c2", span="", kind="given", formal=F("14*f + 3*g", "1402")),
        Claim(id="c3", span="", kind="step", formal=F("4*f", "8"), depends_on=["c1", "c2"]),
        Claim(id="c4", span="", kind="step", formal=F("4*f", "9"), depends_on=["c1", "c2"]),
    ]))
    assert [c.status for c in e.claims] == ["correct", "correct", "correct", "incorrect"]


def test_conclusion_solved_from_uncited_board_equations():
    q = [Quantity(id="q1", name="eq1", value="8*f + 2*g = 932", source="problem_text"),
         Quantity(id="q2", name="eq2", value="14*f + 3*g = 1402", source="problem_text")]
    e = check(ex([Claim(id="c1", span="", kind="conclusion", formal=F("5*f + 5*g", "2300"))], q))
    assert e.claims[0].status == "correct"
    assert "solved from the problem's" in e.claims[0].rationale.pivot


def test_uncited_earlier_claim_still_not_used():
    e = check(ex([
        Claim(id="c1", span="", kind="given", formal=F("4*x", "16")),
        Claim(id="c2", span="", kind="step", formal=F("x + 1", "5")),  # does not cite c1
    ]))
    assert e.claims[1].status == "unresolved"
    assert "does not depend on" in e.claims[1].rationale.pivot


def test_calculus_forms_are_evaluated():
    e = check(ex([
        Claim(id="c1", span="", kind="step", formal=F("Derivative(x**2, x)", "2*x")),
        Claim(id="c2", span="", kind="step", formal=F("Integral(2*x, (x, 0, 3))", "9")),
        Claim(id="c3", span="", kind="step", formal=F("Limit((x - x*cos(x))/(x - sin(x)), x, 0)", "3")),
        Claim(id="c4", span="", kind="step", formal=F("Derivative(x**3, x)", "3*x")),
    ]))
    assert [c.status for c in e.claims] == ["correct", "correct", "correct", "unresolved"]


def test_wrong_derivative_with_constant_gap_is_incorrect():
    e = check(ex([Claim(id="c1", span="", kind="step", formal=F("Derivative(x**2 + 3*x, x)", "2*x + 4"))]))
    assert e.claims[0].status == "incorrect"


def test_setup_equation_is_accepted_and_chain_resolves():
    e = check(ex([
        Claim(id="c1", span="", kind="step", formal=F("2*((3*x+10)+(x+12))", "76")),
        Claim(id="c2", span="", kind="step", formal=F("4*x+22", "38"), depends_on=["c1"]),
    ]))
    assert [c.status for c in e.claims] == ["correct", "correct"]
    assert "set-up equation" in e.claims[0].rationale.pivot


def test_second_equation_in_same_unknown_is_not_a_setup():
    e = check(ex([
        Claim(id="c1", span="", kind="given", formal=F("4*x", "16")),
        Claim(id="c2", span="", kind="step", formal=F("4*x", "20")),  # uncited, contradicts c1: stays unresolved
    ]))
    assert e.claims[1].status == "unresolved"


def test_dependency_on_method_claim_is_not_missing():
    e = check(ex([
        Claim(id="c1", span="", kind="method", formal=None),
        Claim(id="c2", span="", kind="step", formal=F("2*3", "6"), depends_on=["c1"]),
    ]))
    assert e.claims[1].status == "correct" and e.claims[1].rationale is None


# --- student-solution mode: calculus with substitutions ----------------------------------------

def test_substitution_definition_with_free_symbols():
    e = check(ex([Claim(id="c1", span="", kind="step", formal=F("u", "sqrt(x)"))]))
    assert e.claims[0].status == "correct" and "defines u = sqrt(x)" in e.claims[0].rationale.pivot


def test_rearrangement_of_problem_equation_confirmed_numerically():
    q = Quantity(id="q1", name="curve", value="sqrt(x) + sqrt(y) = sqrt(6)", source="problem_text")
    e = check(ex([
        Claim(id="c1", span="", kind="step", formal=F("sqrt(y)", "sqrt(6) - sqrt(x)"), depends_on=["q1"]),
        Claim(id="c2", span="", kind="step", formal=F("sqrt(y)", "sqrt(6) + sqrt(x)"), depends_on=["q1"]),
    ], [q]))
    assert e.claims[0].status == "correct" and "sampled" in e.claims[0].rationale.pivot
    assert e.claims[1].status == "unresolved"


def test_integral_substitution_chain():
    e = check(ex([
        Claim(id="c1", span="", kind="step", formal=F("y", "(sqrt(6) - sqrt(x))**2")),
        Claim(id="c2", span="", kind="step", formal=F("V", "pi*Integral(y**2, (x, 0, 6))")),
        Claim(id="c3", span="", kind="step", formal=F("V", "pi*Integral((sqrt(6) - sqrt(x))**4, (x, 0, 6))"), depends_on=["c1", "c2"]),
        Claim(id="c4", span="", kind="step", formal=F("V", "2*pi*Integral(u*(sqrt(6) - u)**4, (u, 0, sqrt(6)))"), depends_on=["c3"]),
        Claim(id="c5", span="", kind="conclusion", formal=F("V", "72*pi/5"), depends_on=["c4"]),
        Claim(id="c6", span="", kind="conclusion", formal=F("V", "73*pi/5"), depends_on=["c4"]),
    ]))
    assert [c.status for c in e.claims] == ["correct"] * 5 + ["incorrect"]


def test_uncited_definitions_are_read_by_name():
    e = check(ex([
        Claim(id="c1", span="", kind="step", formal=F("y", "(sqrt(6) - sqrt(x))**2")),
        Claim(id="c2", span="", kind="step", formal=F("V", "pi*Integral(y**2, (x, 0, 6))")),
        Claim(id="c3", span="", kind="conclusion", formal=F("V", "72*pi/5")),
    ]))
    assert e.claims[2].status == "correct" and "taken from c2 by name" in e.claims[2].rationale.pivot


def test_volume_substitution_step_from_real_extraction():
    # Dependencies as the extractor produced them on U-MATH 0cdec09c: a definition, a structural rewrite
    # of that definition, a variable change, and two trivial equalities. The u-integral equals the x-integral.
    e = check(ex([
        Claim(id="c2", span="", kind="step", formal=F("y", "(sqrt(6) - sqrt(x))**2")),
        Claim(id="c5", span="", kind="step", formal=F("V", "pi*Integral(y**2, (x, 0, 6))"), depends_on=["c2"]),
        Claim(id="c6", span="", kind="step", formal=F("pi*Integral(y**2, (x, 0, 6))", "pi*Integral((sqrt(6)-sqrt(x))**4, (x, 0, 6))"), depends_on=["c2"]),
        Claim(id="c7", span="", kind="step", formal=F("u", "sqrt(x)")),
        Claim(id="c8", span="", kind="step", formal=F("x", "u**2"), depends_on=["c7"]),
        Claim(id="c9", span="", kind="step", formal=F("Derivative(u**2, u)", "2*u"), depends_on=["c8"]),
        Claim(id="c10", span="", kind="step", formal=F("sqrt(0)", "0"), depends_on=["c7"]),
        Claim(id="c11", span="", kind="step", formal=F("sqrt(6)", "sqrt(6)"), depends_on=["c7"]),
        Claim(id="c12", span="", kind="step", formal=F("V", "pi*Integral(2*u*(sqrt(6)-u)**4, (u, 0, sqrt(6)))"),
              depends_on=["c5", "c6", "c8", "c9", "c10", "c11"]),
        Claim(id="c13", span="", kind="step", formal=F("V", "pi*Integral(2*u*(sqrt(6)-u)**3, (u, 0, sqrt(6)))"),
              depends_on=["c5", "c6", "c8", "c9", "c10", "c11"]),
    ]))
    assert [c.status for c in e.claims] == ["correct"] * 9 + ["incorrect"], [(c.id, c.status, c.rationale and c.rationale.pivot) for c in e.claims]


def test_taylor_series_steps_compared_up_to_order():
    e = check(ex([
        Claim(id="c1", span="", kind="step", formal=F("cos(x)", "1 - x**2/2 + x**4/24 + O(x**6)")),
        Claim(id="c2", span="", kind="step", formal=F("x - x*cos(x)", "x*(x**2/2 - x**4/24 + O(x**6))"), depends_on=["c1"]),
        Claim(id="c3", span="", kind="step", formal=F("sin(x)", "x - x**3/6 + x**5/100 + O(x**7)")),
    ]))
    assert [c.status for c in e.claims] == ["correct", "correct", "incorrect"]
    assert "x**5/600" in e.claims[2].rationale.pivot


def test_setup_equation_with_named_problem_quantities():
    q = [Quantity(id="q1", name="length", value="3*x + 10", source="problem_text"),
         Quantity(id="q2", name="width", value="x + 12", source="problem_text"),
         Quantity(id="q3", name="perimeter", value="76", source="problem_text")]
    e = check(ex([
        Claim(id="c1", span="", kind="step", formal=F("2*((3*x+10)+(x+12))", "76"), depends_on=["q1", "q2", "q3"]),
        Claim(id="c2", span="", kind="step", formal=F("8*x + 44", "76"), depends_on=["c1"]),
        Claim(id="c3", span="", kind="step", formal=F("x", "4"), depends_on=["c2"]),
    ], q))
    assert [c.status for c in e.claims] == ["correct"] * 3, [(c.id, c.status, c.rationale and c.rationale.pivot) for c in e.claims]


def test_checker_exception_becomes_unresolved(monkeypatch):
    import tutor_verifier.check as m
    def boom(*a, **k):
        raise RuntimeError("kaboom")
    monkeypatch.setattr(m, "_check_one", boom)
    e = check(ex([Claim(id="c1", span="", kind="step", formal=F("1", "1"))]))
    assert e.claims[0].status == "unresolved" and "kaboom" in e.claims[0].rationale.pivot
