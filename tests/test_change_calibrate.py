"""The no-change test with a segmenter whose behaviour is known."""

import json

import nibabel as nib
import numpy as np
import pytest
from scipy import ndimage

from src.change.calibrate import measure, second_visit


def _head(tmp_path):
    """One smooth random head of 120 mm with a bright ball, as four BraTS-like files."""
    affine = np.diag([-2.0, -2.0, 2.0, 1.0])
    index = np.indices((64, 64, 64)) - 31.5
    distance = np.sqrt((index**2).sum(axis=0))
    rng = np.random.default_rng(1)
    image = ndimage.gaussian_filter(rng.normal(size=distance.shape), 1.8)
    image = 100 + 30 * image / image.std()
    image[np.sqrt(((index - 8) ** 2).sum(axis=0)) < 7] = 400
    image = np.where(distance < 29, np.clip(image, 1, None), 0).astype(np.float32)
    paths = []
    for name in ("flair", "t1", "t1ce", "t2"):
        paths.append(str(tmp_path / f"p_{name}.nii.gz"))
        nib.save(nib.Nifti1Image(image, affine), paths[-1])
    return {"case_id": "p", "image": paths}


def test_a_steady_segmenter_stays_below_the_limit_and_a_wobbling_one_does_not(tmp_path):
    case = _head(tmp_path)
    calls = []

    def bright(images, out, grow=0):
        source = nib.load(images[0])
        data = np.asarray(source.dataobj)
        mask = ndimage.binary_opening(data > 0.62 * data.max())
        if grow:
            mask = ndimage.binary_dilation(mask, iterations=grow) & (data > 0)
        nib.save(nib.Nifti1Image(mask.astype(np.uint8) * 2, source.affine), out)
        calls.append(images)

    steady = measure([case], bright, tmp_path / "steady")
    assert calls[0] == case["image"] and calls[1] != case["image"]         # segmented as it is, and "scanned again"
    assert steady["not_aligned"] == 0 and steady["with_false_new_foci"] == 0
    assert steady["summary"]["WT"]["n"] == 1 and steady["summary"]["WT"]["above_limit"] == 0
    assert steady["summary"]["ET"]["n"] == 0                                # this segmenter never marks ET

    wobbling = measure([case], lambda images, out: bright(images, out, grow=5 * ("again" in images[0])), tmp_path / "wobbling")
    assert wobbling["summary"]["WT"]["above_limit"] == 1
    assert wobbling["summary"]["WT"]["shell_mm"][0] > 1.0
    json.dumps(wobbling)


def test_the_second_visit_is_the_same_head_moved():
    rng = np.random.default_rng(0)
    image = np.zeros((40, 40, 40), dtype=np.float32)
    image[10:20, 10:20, 10:20] = 100
    pose = np.eye(4)
    pose[0, 3] = -5.0                                                       # what is at x = 10 now was at x = 5
    again = second_visit(image, np.eye(4), pose, rng)
    assert np.argwhere(again > 0).min(axis=0) == pytest.approx([15, 10, 10])
    assert np.argwhere(again > 0).max(axis=0) == pytest.approx([24, 19, 19])
    assert again.dtype == np.float32 and again[0, 0, 0] == 0
