"""UTSW-Glioma masks: which codes mean what, and masks whose labels were averaged."""

import csv
import json

import nibabel as nib
import numpy as np
import pytest
from scipy import ndimage

from src.brats.utsw_masks import _one, read_grades, repair, surface_share, to_brats


def tumour(enhancing: bool = True) -> np.ndarray:
    """Edema (2) around an enhancing shell (4) around necrosis (1), BraTS 2021 style."""
    r = np.sqrt(sum((g - 24) ** 2 for g in np.indices((48, 48, 48))))
    mask = np.zeros(r.shape, dtype=np.int16)
    mask[r < 19] = 2
    if enhancing:
        mask[r < 12], mask[r < 7] = 4, 1
    return mask


def blurred(mask: np.ndarray, shift=(0.4, 0.5, 0.3)) -> np.ndarray:
    """What happens when a mask is moved to another grid as if its labels were brightnesses."""
    return np.rint(ndimage.shift(mask.astype(np.float32), shift, order=1)).astype(np.int16)


def dice(a, b):
    return 2 * (a & b).sum() / (a.sum() + b.sum())


def test_an_intact_mask_is_not_touched():
    for mask in (tumour(), tumour(enhancing=False)):
        assert surface_share(mask) == 0
        result, done = to_brats(mask)
        assert done == "as_is" and (result == mask).all()


def test_a_blurred_mask_is_recognised_and_repaired():
    truth, broken = ndimage.shift(tumour(), (0.4, 0.5, 0.3), order=0), blurred(tumour())
    assert (broken == 3).any() and surface_share(broken) > 0.5
    result, done = to_brats(broken)
    assert done == "repaired" and set(np.unique(result)) == {0, 1, 2, 4}
    for labels, least in (((1, 2, 4), .96), ((1, 4), .94), ((4,), .92), ((1,), .9)):
        assert dice(np.isin(result, labels), np.isin(truth, labels)) > least, labels
    assert dice(np.isin(broken, (1, 4)), np.isin(truth, (1, 4))) < .8           # without the repair


def test_the_false_necrosis_around_a_tumour_that_does_not_enhance_disappears():
    broken = blurred(tumour(enhancing=False))
    assert (broken == 1).any()
    result, _ = to_brats(broken)
    assert set(np.unique(result)) == {0, 2}


def test_one_group_outside_the_enhancing_part_becomes_label_2():
    mask = np.where(tumour() == 4, 4, np.where(tumour() > 0, 3, 0))
    result, done = to_brats(mask)
    assert done == "single_group" and ((result == 2) == (mask == 3)).all() and ((result == 4) == (mask == 4)).all()


def test_codes_nobody_explained_are_refused():
    mask = tumour()
    mask[mask == 1] = 3                         # 3 beside 2 without the skin of a blurred mask
    with pytest.raises(ValueError, match="meaning unknown"):
        to_brats(mask)
    with pytest.raises(ValueError, match="Unknown codes"):
        to_brats(np.where(tumour() == 1, 7, 0))
    with pytest.raises(ValueError, match="empty"):
        to_brats(np.zeros((8, 8, 8)))


def test_repair_survives_a_tumour_without_any_trusted_voxel_nearby():
    mask = np.zeros((12, 12, 12), dtype=np.int16)
    mask[5:7, 5, 5] = 1
    assert set(np.unique(repair(mask))) <= {0, 1, 2, 4}


def test_a_patient_is_written_with_grade_and_brightness(tmp_path):
    mask = tumour()
    (tmp_path / "BT0001").mkdir()
    nib.save(nib.Nifti1Image(np.where(mask == 4, 9, mask).astype(np.float32), np.eye(4)), tmp_path / "BT0001/BT0001_t1ce.nii.gz")
    path = tmp_path / "BT0001_rtumorseg_manual_correction.nii.gz"
    nib.save(nib.Nifti1Image(mask.astype(np.float32), np.eye(4)), path)
    row = _one(path, "3", tmp_path, tmp_path)
    assert (row["case_id"], row["grade"], row["mask"], row["et_brightest"]) == ("BT0001", "3", "as_is", 1)
    assert (np.asarray(nib.load(tmp_path / "BT0001/BT0001_seg.nii.gz").dataobj) == mask).all()
    with open(tmp_path / "c.tsv", "w", newline="") as fh:
        csv.writer(fh, delimiter="\t").writerows([["Subject ID", "Tumor Grade"], ["BT0001", "3"], ["BT0002", "NA"]])
    assert read_grades(tmp_path / "c.tsv") == {"BT0001": "3", "BT0002": "?"}
