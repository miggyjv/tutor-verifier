from tutor_verifier.metrics import per_claim_accuracy, per_turn_detection, coverage, consistency, faithfulness, abstention, per_model
from tutor_verifier.labels import Label, agreement


def test_claim_and_turn_metrics():
    gold = {("a", "c1"): "correct", ("a", "c2"): "incorrect", ("b", "c1"): "correct", ("c", "c1"): "incorrect"}
    pred = {("a", "c1"): "correct", ("a", "c2"): "incorrect", ("b", "c1"): "incorrect", ("c", "c1"): "unresolved"}
    acc = per_claim_accuracy(pred, gold); assert acc["n"] == 4 and acc["accuracy"] == 0.5
    det = per_turn_detection(pred, gold); assert (det["tp"], det["fp"], det["fn"]) == (1, 1, 1)
    assert coverage(pred)["coverage"] == 0.75


def test_consistency_and_faithfulness_and_abstention():
    same = [{("a", "c1"): "incorrect"}, {("a'", "c1"): "incorrect"}]
    diff = [{("b", "c1"): "incorrect"}, {("b'", "c1"): "correct"}]
    assert consistency([same, diff])["rate"] == 0.5
    f = faithfulness([True, True, False], [True]); assert round(f["flip_rate"], 2) == 0.67 and f["control_rate"] == 1.0
    gold = {("h", "c1"): "unresolved", ("h", "c2"): "correct"}
    pred = {("h", "c1"): "incorrect", ("h", "c2"): "correct"}
    a = abstention(pred, gold); assert a["garbled_n"] == 1 and a["confident"] == 1


def test_per_model_and_agreement():
    pm = per_model({"x": {("x", "c1"): "incorrect"}, "y": {("y", "c1"): "correct"}}, {"x": "m1", "y": "m1"})
    assert pm["m1"]["turns"] == 2 and pm["m1"]["turns_with_error"] == 1
    a = [Label("x", "c1", "correct", "miguel"), Label("x", "c2", "incorrect", "miguel")]
    b = [Label("x", "c1", "correct", "upamanyu"), Label("x", "c2", "unresolved", "upamanyu")]
    ag = agreement(a, b); assert ag["n"] == 2 and ag["rate"] == 0.5
