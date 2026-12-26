"""The yardstick of the growth forecast study, on shapes with a known answer."""

import numpy as np
import pytest

from src.forecast.score import compare, dice, passes, shift_edge, shift_to_volume, split_of

ONE = (1.0, 1.0, 1.0)
GRID = np.indices((50, 50, 50)) - 25
RADIUS = np.sqrt((GRID**2).sum(0))
BRAIN = RADIUS < 23


def ball(r):
    return RADIUS <= r


def test_split_is_fixed_and_has_about_the_promised_sizes():
    groups = [split_of(f"PatientID_{i:04d}") for i in range(3000)]
    assert groups == [split_of(f"PatientID_{i:04d}") for i in range(3000)]
    for name, share in (("dev", 0.6), ("select", 0.2), ("test", 0.2)):
        assert groups.count(name) / 3000 == pytest.approx(share, abs=0.03)


def test_a_growing_ball_is_forecast_by_moving_its_edge():
    now, later = ball(8), ball(11)
    assert dice(shift_edge(now, ONE, 3, BRAIN), later) > 0.97 > dice(now, later)
    assert dice(shift_edge(later, ONE, -3, BRAIN), now) > 0.95
    assert np.array_equal(shift_edge(now, ONE, 0, BRAIN), now)


def test_the_edge_moves_in_mm_not_in_voxels():
    thick = shift_edge(ball(8), (1.0, 1.0, 3.0), 2, np.ones_like(BRAIN))
    assert thick[35, 25, 25] and not thick[25, 25, 35]


def test_growth_stops_at_the_edge_of_the_brain():
    assert not (shift_edge(ball(20), ONE, 10, BRAIN) & ~BRAIN).any()


def test_volume_target_is_met():
    for cm3 in (1.0, 2.5, 6.0):
        assert shift_to_volume(ball(8), ONE, cm3, BRAIN).sum() / 1000 == pytest.approx(cm3, rel=0.12)
    assert not shift_to_volume(ball(8), ONE, 0.0, BRAIN).any()
    empty = np.zeros_like(BRAIN)
    assert not shift_to_volume(empty, ONE, 5.0, BRAIN).any() and dice(empty, empty) is None


def row(patient, new, old, error=1.0, error_same=1.0):
    return {"patient": patient, "dice": new, "dice_same": old, "volume_error": error, "volume_error_same": error_same}


def test_a_patient_with_many_scans_counts_once():
    result = compare([row("a", 0.9, 0.5)] * 9 + [row("b", 0.5, 0.7), row("c", None, None)])
    assert result["dice"]["patients"] == 2 and result["pairs_without_region"] == 1
    assert result["dice"]["difference"]["mean"] == pytest.approx((0.4 - 0.2) / 2)


def test_saying_no_change_never_passes_and_every_condition_counts():
    same = compare([row(str(i), 0.8, 0.8) for i in range(30)])
    assert not passes(same, 0.8)
    better = compare([row(str(i), 0.85, 0.8) for i in range(30)])
    assert passes(better, 0.8) and not passes(better, 0.5) and not passes(better, 0.99)
    worse_volume = compare([row(str(i), 0.85, 0.8, error=3.0) for i in range(30)])
    assert not passes(worse_volume, 0.8)


def test_half_defined_pairs_are_refused():
    with pytest.raises(ValueError, match="only one of"):
        compare([row("a", 0.5, None)])
