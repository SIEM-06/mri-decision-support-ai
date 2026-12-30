"""Label definition per source, and recognising the same scan under another name."""

import nibabel as nib
import numpy as np
import pytest

from src.brats.label_audit import audit, count_labels, older_scans, read_cases
from src.brats.same_scan import find_same


def _row(case, collection, one, three):
    return {"case_id": case, "collection": collection, "label_1": str(one), "label_2": "500", "label_3": str(three)}


ROWS = [_row("a", "new", 0, 0), _row("b", "new", 90, 40), _row("c", "old", 70, 0), _row("d", "old", 80, 30),
        _row("e", "bright", 10, 20)]


def test_each_source_is_judged_by_its_tumours_that_do_not_enhance():
    assert {k: v["verdict"] for k, v in audit(ROWS).items()} == {"new": "2021", "old": "older", "bright": "unknown"}
    assert older_scans(ROWS) == ["c", "d"]


def test_both_spellings_of_enhancing_tumour_are_counted():
    assert count_labels(np.array([0, 1, 2, 2, 4])) == count_labels(np.array([0, 1, 2, 2, 3])) == {
        "label_1": 1, "label_2": 2, "label_3": 1}


@pytest.mark.parametrize("labels", [[0, 5], [0, 3, 4], [0, 0.5]])
def test_a_mask_with_other_labels_is_refused(labels):
    with pytest.raises(ValueError):
        count_labels(np.array(labels))


def test_published_table_finds_the_two_older_sources():
    rows = read_cases("results/v4_veri/brats2023_gli.csv")
    verdicts = audit(rows)
    assert len(rows) == 1251
    assert {k for k, v in verdicts.items() if v["verdict"] == "older"} == {"TCGA-LGG", "Collection 4"}


def _scan(path, seed, gain=1.0, noise=0.0):
    rng = np.random.default_rng(seed)
    volume = np.zeros((48, 48, 32), dtype=np.float32)
    volume[8:40, 8:40, 4:28] = rng.uniform(100, 900, (32, 32, 24)) * gain + rng.normal(0, 1 + noise, (32, 32, 24))
    nib.save(nib.Nifti1Image(volume, np.diag([-1, -1, 1, 1])), path)
    return path


def test_the_same_scan_is_found_and_a_missing_one_is_not_guessed(tmp_path):
    candidates = {f"new{i}": _scan(tmp_path / f"new{i}.nii.gz", i) for i in range(6)}
    wanted = {"old4": _scan(tmp_path / "old4.nii.gz", 4, gain=1.3), "gone": _scan(tmp_path / "gone.nii.gz", 99)}
    found = find_same(wanted, candidates, workers=2)
    assert found["old4"]["match"] == "new4"
    assert found["gone"]["match"] is None


def test_two_equal_candidates_are_not_decided(tmp_path):
    candidates = {n: _scan(tmp_path / f"{n}.nii.gz", 1) for n in ("x", "y")}
    assert find_same({"w": _scan(tmp_path / "w.nii.gz", 1)}, candidates)["w"]["match"] is None
