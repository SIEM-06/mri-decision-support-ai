"""The rule that decides about version 4, tried on made-up scores."""

import copy

import pytest

from src.brats.v4_verdict import verdict


def _row(et, wt=0.9, true_et=1.0):
    return {"dice_TC": "0.5", "dice_WT": str(wt), "dice_ET": str(et), "true_cm3_WT": "30", "true_cm3_ET": str(true_et),
            "pred_cm3_ET": "0" if true_et == 0 and et == 1 else "1"}


def _setting():
    ucsf = {f"UCSF-PDGM-{n:04d}": _row(0.4 + n % 5 / 50) if n < 30 else _row(0.85) for n in range(60)}
    grades = {n: "4" if n >= 30 else "2" if n % 2 else "3" for n in range(60)}
    own = {f"own{n}": _row(0.8) for n in range(20)}
    better = {i: {**r, "dice_ET": str(float(r["dice_ET"]) + (0.1 if float(r["dice_ET"]) < 0.8 else 0))} for i, r in ucsf.items()}
    return ucsf, better, grades, own


def test_a_real_gain_in_low_grades_ships():
    old, new, grades, own = _setting()
    result = verdict(old, new, grades, own, copy.deepcopy(own))
    assert result["ships"]
    assert result["conditions"]["1_ucsf_grade_2_3_ET"]["mean"] == pytest.approx(0.1)


def test_each_condition_can_stop_it():
    old, new, grades, own = _setting()
    assert not verdict(old, old, grades, own, own)["conditions"]["1_ucsf_grade_2_3_ET"]["passed"]
    silent = copy.deepcopy(new)
    for n in range(8):
        silent[f"UCSF-PDGM-{n:04d}"]["dice_ET"] = "0"
    assert not verdict(old, silent, grades, own, own)["conditions"]["2_ucsf_grade_2_3_missed_ET"]["passed"]
    worse = {i: {**r, "dice_WT": "0.8"} if int(i[-4:]) >= 30 else r for i, r in new.items()}
    assert not verdict(old, worse, grades, own, own)["conditions"]["3_ucsf_grade_4_common"]["passed"]
    own_worse = {i: {**r, "dice_WT": "0.8"} for i, r in own.items()}
    result = verdict(old, new, grades, own, own_worse)
    assert not result["conditions"]["4_own_test_common"]["passed"] and not result["ships"]


def test_other_patients_or_other_masks_are_refused():
    old, new, grades, own = _setting()
    with pytest.raises(ValueError, match="different patients"):
        verdict(old, new, grades, own, dict(list(own.items())[1:]))
    with pytest.raises(ValueError, match="different masks"):
        verdict(old, new, grades, own, {i: {**r, "true_cm3_ET": "2"} for i, r in own.items()})
