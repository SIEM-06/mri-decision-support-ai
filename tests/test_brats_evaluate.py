"""Tests for the summary statistics written by evaluate."""

import json
import math

import pytest

pytest.importorskip("monai")

from src.brats.evaluate import _dice_stats, _hd95_stats  # noqa: E402


def test_hd95_stats_skip_undefined_cases_but_count_them():
    stats = _hd95_stats([2.0, math.nan, 4.0, 0.0])
    assert stats["mean"] == pytest.approx(2.0)
    assert stats["median"] == pytest.approx(2.0)
    assert stats["min"] == 0.0 and stats["max"] == 4.0
    assert stats["num_finite"] == 3 and stats["num_undefined"] == 1


def test_hd95_stats_with_no_defined_value_give_null_not_a_number():
    stats = _hd95_stats([math.nan, math.nan])
    assert stats["mean"] is None and stats["max"] is None
    assert stats["num_undefined"] == 2
    json.dumps(stats, allow_nan=False)   # still valid strict JSON


def test_dice_stats_are_unchanged():
    assert _dice_stats([1.0, 0.5, 0.0]) == pytest.approx(
        {"mean": 0.5, "median": 0.5, "std": (1 / 6) ** 0.5, "min": 0.0}
    )
