"""The label-definition diagnosis: hand-made patients whose answer is known."""

import numpy as np
import pytest

from src.brats.label_gap import measure, summarise


def _patient(pred_labels, true_labels):
    from src.brats.data import brats_labels_to_regions

    return measure(brats_labels_to_regions(np.array(pred_labels).reshape(1, 1, -1)), np.array(true_labels).reshape(1, 1, -1))


def test_core_that_the_expert_calls_edema_costs_tc_but_not_the_common_score():
    row = _patient([1, 1, 2, 0], [2, 2, 2, 0])
    assert row["dice_TC"] == 0 and row["dice_common"] == 1 and row["dice_WT_without_ET"] == 1
    assert row["tc_wrong_edema_share"] == 1 and row["tc_precision"] == 0 and row["tc_recall"] is None


def test_wrong_core_is_split_between_edema_and_background():
    row = _patient([1, 1, 1, 1], [1, 2, 0, 0])
    assert (row["tc_wrong_in_edema"], row["tc_wrong_in_background"]) == (1, 2)
    assert row["tc_precision"] == 0.25 and row["tc_recall"] == 1


def test_invented_and_missed_enhancement_are_counted_apart():
    rows = [_patient([4, 2], [2, 2]), _patient([2, 2], [2, 2]), _patient([2, 2], [4, 2]), _patient([4, 2], [4, 2])]
    et = summarise(rows)["et"]
    assert (et["true_empty"], et["empty_and_dice_0"], et["invented_voxels"]) == (2, 1, [1])
    assert (et["true_present"], et["missed_completely"]) == (2, 1)
    assert et["dice_when_present"]["mean"] == pytest.approx(0.5)
    # A limit of 100 voxels removes the invented voxel, and the real one too.
    assert et["limit_100"]["empty_and_dice_0"] == 0 and et["limit_100"]["found_before_lost_now"] == 1
