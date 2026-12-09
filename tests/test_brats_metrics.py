"""Tests for Dice and tumour volume measurements."""

import numpy as np
import pytest

from src.brats.metrics import dice_per_region, region_volumes_cm3


def test_dice_is_one_for_identical_masks_and_zero_for_disjoint_masks():
    a = np.zeros((3, 4, 4, 4), dtype=bool)
    a[:, :2] = True
    b = ~a
    assert dice_per_region(a, a) == pytest.approx([1.0, 1.0, 1.0])
    assert dice_per_region(a, b) == pytest.approx([0.0, 0.0, 0.0])


def test_dice_matches_hand_computed_overlap():
    pred = np.zeros((1, 10), dtype=bool)
    target = np.zeros((1, 10), dtype=bool)
    pred[0, :4] = True      # 4 voxels
    target[0, 2:8] = True   # 6 voxels, 2 shared
    assert dice_per_region(pred, target) == pytest.approx([2 * 2 / (4 + 6)])


def test_dice_when_region_absent_in_both_is_one_and_false_alarm_is_zero():
    empty = np.zeros((1, 5), dtype=bool)
    alarm = empty.copy()
    alarm[0, 0] = True
    assert dice_per_region(empty, empty) == pytest.approx([1.0])
    assert dice_per_region(alarm, empty) == pytest.approx([0.0])


def test_region_volumes_use_voxel_spacing():
    regions = np.zeros((3, 10, 10, 10), dtype=bool)
    regions[1, :5] = True  # WT: 500 voxels
    vols = region_volumes_cm3(regions, spacing_mm=(1.0, 1.0, 2.0))
    assert vols == {"TC": 0.0, "WT": pytest.approx(1.0), "ET": 0.0}  # 500 * 2 mm3 = 1 cm3
