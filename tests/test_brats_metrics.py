"""Tests for Dice, HD95 and tumour volume measurements."""

import math

import numpy as np
import pytest

pytest.importorskip("monai")

from src.brats.metrics import dice_per_region, hd95_per_region, region_volumes_cm3  # noqa: E402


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


# ---- HD95 -------------------------------------------------------------

def _cube_mask(start, size, shape=(20, 20, 20)):
    m = np.zeros(shape, dtype=bool)
    m[start[0]:start[0] + size, start[1]:start[1] + size, start[2]:start[2] + size] = True
    return m


def test_hd95_is_zero_for_identical_masks():
    a = _cube_mask((5, 5, 5), 5)[None]
    assert hd95_per_region(a, a, (1.0, 1.0, 1.0)) == pytest.approx([0.0])


def test_hd95_measures_a_shift_in_millimetres_using_voxel_size():
    pred = _cube_mask((5, 5, 5), 5)[None]
    truth = _cube_mask((8, 5, 5), 5)[None]           # same cube moved 3 voxels along axis 0
    assert hd95_per_region(pred, truth, (1.0, 1.0, 1.0)) == pytest.approx([3.0])
    assert hd95_per_region(pred, truth, (2.0, 1.0, 1.0)) == pytest.approx([6.0])   # 2 mm voxels


def test_hd95_empty_mask_convention():
    empty = np.zeros((1, 10, 10, 10), dtype=bool)
    blob = _cube_mask((2, 2, 2), 3, shape=(10, 10, 10))[None]
    assert hd95_per_region(empty, empty, (1, 1, 1)) == [0.0]          # both empty: correct, 0 mm
    assert math.isnan(hd95_per_region(blob, empty, (1, 1, 1))[0])     # invented region: undefined
    assert math.isnan(hd95_per_region(empty, blob, (1, 1, 1))[0])     # missed region: undefined


def test_hd95_scores_each_region_separately():
    pred = np.stack([_cube_mask((5, 5, 5), 5), _cube_mask((5, 5, 5), 5), np.zeros((20, 20, 20), bool)])
    truth = np.stack([_cube_mask((5, 5, 5), 5), _cube_mask((7, 5, 5), 5), np.zeros((20, 20, 20), bool)])
    assert hd95_per_region(pred, truth, (1, 1, 1)) == pytest.approx([0.0, 2.0, 0.0])


def test_hd95_rejects_shape_mismatch():
    with pytest.raises(ValueError, match="Shape mismatch"):
        hd95_per_region(np.zeros((1, 4, 4, 4)), np.zeros((1, 4, 4, 5)), (1, 1, 1))
