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
