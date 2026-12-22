"""Hand-calculated numbers on scans that are off-centre, anisotropic or stored upside down."""

import json

import numpy as np
import pytest

pytest.importorskip("fastapi")
nib = pytest.importorskip("nibabel")

from backend import report  # noqa: E402
from backend.cases import CaseStore  # noqa: E402
from tests.test_storage_safety import AFFINE, SHAPE, _correct, _finished_case, _labels  # noqa: E402

HEAD_FIRST = np.diag([-1.0, -2.0, -3.0, 1.0])       # LPI: slice 0 is at the top of the head


def _json(folder):
    return json.loads((folder / "case.json").read_text(encoding="utf-8"))


# ---- the brain, not the middle of the picture, decides about left and right ----------------------------
@pytest.mark.parametrize("brain, side, crosses", [
    (slice(2, 38), "right", False),         # midline 19.5; the mask covers 14..21 of the first axis (to the Left)
    (slice(0, 24), "left", False),          # midline 11.5
    (slice(4, 34), "right", True),          # midline 18.5: 5 columns right of it, 3 left
])
def test_the_midline_is_that_of_the_brain(tmp_path, brain, side, crosses):
    labels = np.zeros(SHAPE, np.uint8)
    labels[(slice(14, 18) if not crosses and side == "right" else slice(14, 22)), 5:9, 6:10] = 2
    analysis = _json(_finished_case(tmp_path, labels=labels, brain=brain))["analysis"]
    assert (analysis["side"], analysis["crosses_midline"]) == (side, crosses)


def test_changed_volume_uses_the_real_voxel_size(tmp_path):
    _finished_case(tmp_path / "cases")                                      # the model's box: 8 x 4 x 4 voxels
    store = CaseStore(tmp_path / "cases", tmp_path / "models")
    correction = _correct(store, tmp_path, _labels(3))["correction"]        # five columns of 16 voxels removed
    assert correction["changed_cm3"] == pytest.approx(80 * 0.006)           # a voxel is 1 x 2 x 3 mm
    assert correction["analysis"]["volumes_cm3"]["WT"] == pytest.approx(48 * 0.006)


# ---- slices are counted from the feet, like in the viewer ------------------------------------------------
def _upside_down_labels():
    labels = np.zeros(SHAPE, np.uint8)
    labels[4:12, 5:9, 3] = 2                # stored slice 3 of 20 = the 17th from the feet
    labels[4:12, 5:8, 2] = 4
    return labels


def test_slice_numbers_count_from_the_feet_for_a_head_first_file(tmp_path):
    folder = _finished_case(tmp_path, affine=HEAD_FIRST, labels=_upside_down_labels())
    case = _json(folder)
    analysis = case["analysis"]
    assert analysis["inferior_first"] is True
    assert (analysis["diameters_mm"]["slice_index"], analysis["diameters_mm"]["num_slices"]) == (16, 20)
    assert analysis["et_diameters_mm"]["slice_index"] == 17
    assert analysis["lesions"][0]["diameters_mm"]["slice_index"] == 16
    assert analysis["lesions"][0]["et_diameters_mm"]["slice_index"] == 17
    assert analysis["key_voxel"][2] == 3                                    # still an index into the stored file
    assert int(np.argmax(analysis["slice_profile"]["edema_cm2"])) == 16     # the rail beside the picture agrees
    assert "kesit 17/20" in case["summary"]

    key = report.load_key_slice(case, folder)
    assert key.caption == "kesit 17/20"
    assert np.count_nonzero(key.labels == 2) == 32 and not (key.labels == 4).any()      # the measured slice itself


def _as_saved_before(analysis):
    """The same measurements with the numbering older versions used: that of the file."""
    old = json.loads(json.dumps(analysis))
    del old["inferior_first"]
    for part in (old, *old["lesions"]):
        for name in ("diameters_mm", "et_diameters_mm"):
            if part[name]:
                part[name]["slice_index"] = 19 - part[name]["slice_index"]
    return old


def test_cases_measured_before_are_renumbered_once_at_the_start(tmp_path):
    folder = _finished_case(tmp_path / "cases", affine=HEAD_FIRST, labels=_upside_down_labels())
    now = _json(folder)
    old_analysis, old_summary = _as_saved_before(now["analysis"]), now["summary"].replace("17/20", "4/20")
    old = now | {"analysis": old_analysis, "summary": old_summary,
                 "correction": {"revision": 1, "analysis": old_analysis, "summary": old_summary}}
    (folder / "case.json").write_text(json.dumps(old), encoding="utf-8")

    for _ in range(2):                              # a second start must not turn them back
        case = CaseStore(tmp_path / "cases", tmp_path / "models").get("vaka-1")
        assert case["analysis"] == now["analysis"] == case["correction"]["analysis"]
        assert case["summary"] == now["summary"] == case["correction"]["summary"]
        assert report.load_key_slice(case | {"correction": None}, folder).caption == "kesit 17/20"


def test_ordinary_old_cases_and_unreadable_scans_are_left_alone(tmp_path):
    for case_id, affine in (("duz", AFFINE), ("goruntusuz", HEAD_FIRST)):
        folder = _finished_case(tmp_path / "cases", case_id, affine=affine, labels=_upside_down_labels())
        case = _json(folder)
        (folder / "case.json").write_text(json.dumps(case | {"analysis": _as_saved_before(case["analysis"])}),
                                          encoding="utf-8")
    (tmp_path / "cases" / "goruntusuz" / "flair.nii.gz").write_bytes(b"x")
    before = [_json(tmp_path / "cases" / c) for c in ("duz", "goruntusuz")]
    store = CaseStore(tmp_path / "cases", tmp_path / "models")
    assert [store.get(c) for c in ("duz", "goruntusuz")] == before


def test_an_old_correction_summary_that_names_the_model_is_reworded(tmp_path):
    folder = _finished_case(tmp_path / "cases")
    empty = {"has_tumor": False, "volumes_cm3": {"WT": 0.0, "TC": 0.0, "ET": 0.0}, "diameters_mm": None, "lesions": []}
    case = _json(folder) | {"correction": {
        "revision": 1, "analysis": empty, "summary": "Model bu çalışmada tümör bölgesi işaretlemedi."}}
    (folder / "case.json").write_text(json.dumps(case), encoding="utf-8")
    store = CaseStore(tmp_path / "cases", tmp_path / "models")
    assert store.get("vaka-1")["correction"]["summary"].startswith("Radyolog düzeltmesinde")
