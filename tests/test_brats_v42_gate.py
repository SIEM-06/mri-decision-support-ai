import pytest

from src.brats.v42_gate import gate

GRADES = {"a": "2", "b": "3", "c": "2", "d": "3", "e": "4"}
TRUE = {"a": 1, "b": 1, "c": 0, "d": 0, "e": 5}


def rows(a, b, c, d, e=0.9):
    dice = dict(zip("abcde", (a, b, c, d, e)))
    return {i: {"dice_ET": v, "dice_WT": 0.95, "true_cm3_ET": TRUE[i], "pred_cm3_ET": float(v > 0) if TRUE[i] else float(v == 0)}
            for i, v in dice.items()}


V3 = rows(0.5, 0.0, 0.0, 0.0)


def test_better_on_both_sides_opens_the_test():
    assert gate(V3, rows(0.5, 0.3, 1.0, 1.0), GRADES, ["e"])["open_test"]


@pytest.mark.parametrize("new, failed", [
    (rows(0.0, 0.0, 1.0, 1.0), "1_lower_grade_with_ET"),
    (rows(0.3, 0.1, 1.0, 1.0), "1_lower_grade_with_ET"),
    (rows(0.5, 0.3, 0.0, 0.0), "2_without_ET"),
    (rows(0.5, 0.3, 1.0, 1.0, 0.6), "3_common_on_shared"),
])
def test_each_rule_can_close_it(new, failed):
    result = gate(V3, new, GRADES, ["e"])
    assert not result["open_test"]
    assert [k for k, c in result["conditions"].items() if not c["passed"]] == [failed]
