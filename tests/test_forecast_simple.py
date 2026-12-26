"""Simple growth forecasts on artificial tumours whose growth is known."""

import numpy as np
import pytest

from src.forecast.simple import coverage, fit_edge_speed, fit_range, own_trend

RADIUS = np.sqrt(((np.indices((40, 40, 40)) - 20) ** 2).sum(0))
BRAIN = RADIUS < 19


def pairs(change_mm):
    return [{"patient": str(i), "now": RADIUS <= r, "later": RADIUS <= r + change_mm, "brain": BRAIN,
             "spacing": (1.0, 1.0, 1.0), "days": 50.0} for i, r in enumerate((6, 8, 10))]


def test_known_speed_is_recovered():
    assert fit_edge_speed(pairs(2)) == pytest.approx(0.04, abs=0.011)
    assert fit_edge_speed(pairs(-2)) == pytest.approx(-0.04, abs=0.011)


def test_nothing_moves_when_nothing_moved():
    assert fit_edge_speed(pairs(0)) == 0


def test_own_trend_goes_on_but_is_limited():
    assert own_trend(10, 20, 60, 60) == pytest.approx(40)
    assert own_trend(20, 10, 60, 30) == pytest.approx(10 / 2**0.5)
    assert own_trend(1, 20, 10, 100) == 80 and own_trend(0, 5, 10, 10) == 5
    with pytest.raises(ValueError):
        own_trend(1, 2, 0, 10)


def test_eighty_percent_range_holds_on_new_patients_of_the_same_kind():
    rng = np.random.default_rng(1)
    true = 20 * np.exp(rng.normal(0, 0.5, 4000))
    guess = np.full(4000, 20.0)
    factors = fit_range(guess[:2000], true[:2000])
    assert factors[0] < 1 < factors[1]
    assert coverage(guess[2000:], true[2000:], factors) == pytest.approx(0.8, abs=0.03)
