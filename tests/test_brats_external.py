"""The external test on (fake) UCSF-PDGM patients: finding files, refusing doubt, groups, resuming."""

import csv
import json
import shutil

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("monai")
nib = pytest.importorskip("nibabel")

import src.brats.external as external  # noqa: E402
from src.brats.external import ExternalDataError, find_patients, format_summary, read_brats21_ids, run_external  # noqa: E402
from src.brats.synthetic import make_synthetic_ucsf  # noqa: E402

KINDS = ("T1", "T1c", "T2", "FLAIR")


@pytest.fixture
def ucsf(tmp_path):
    return make_synthetic_ucsf(tmp_path / "ucsf", num_cases=6)


def _touch(root, folder, kinds):
    (root / folder).mkdir(parents=True, exist_ok=True)
    stem = folder.removesuffix("_nifti")
    for kind in kinds:
        (root / folder / f"{stem}_{kind}.nii.gz").touch()


def _meta(path, rows, header="ID,BraTS21 ID"):
    path.write_text("\n".join([header, *rows]) + "\n")
    return path


# ---- finding files ----------------------------------------------------------------------
def test_folder_names_with_and_without_suffix_and_nested_folders_are_found(tmp_path):
    full = (*KINDS, "tumor_segmentation", "brain_segmentation", "ADC")
    _touch(tmp_path, "UCSF-PDGM-0004_nifti", full)
    _touch(tmp_path, "UCSF-PDGM-0007", full)
    _touch(tmp_path / "UCSF-PDGM-0009", "UCSF-PDGM-0009_nifti", full)       # one folder inside another
    _touch(tmp_path, "UCSF-PDGM-0004_FU003d_nifti", full)
    cases, excluded, variant = find_patients(tmp_path)
    assert [c["case_id"] for c in cases] == ["UCSF-PDGM-0004", "UCSF-PDGM-0007", "UCSF-PDGM-0009"] and variant == "plain"
    # channel order of the model: flair, t1, t1ce, t2
    assert [p.split("_")[-1] for p in cases[0]["image"]] == ["FLAIR.nii.gz", "T1.nii.gz", "T1c.nii.gz", "T2.nii.gz"]
    assert excluded == [{"exam": "UCSF-PDGM-0004_FU003d_nifti", "reason": "follow-up examination"}]


def test_one_variant_is_used_for_everybody(tmp_path):
    bias = [f"{k}_bias" for k in KINDS]
    _touch(tmp_path, "UCSF-PDGM-0001_nifti", [*KINDS, *bias, "tumor_segmentation"])
    _touch(tmp_path, "UCSF-PDGM-0002_nifti", [*bias, "tumor_segmentation"])
    cases, _, variant = find_patients(tmp_path)
    assert variant == "bias" and all(p.endswith("_bias.nii.gz") for c in cases for p in c["image"])
    # Explicitly asked for: the patient without it is listed, not silently mixed in.
    cases, excluded, _ = find_patients(tmp_path, "plain")
    assert len(cases) == 1 and excluded[0]["exam"] == "UCSF-PDGM-0002_nifti"
    # Nobody's set is complete in one variant: mixing would be guessing.
    _touch(tmp_path, "UCSF-PDGM-0003_nifti", ["T1", "T1c_bias", "T2", "FLAIR", "tumor_segmentation"])
    with pytest.raises(ExternalDataError, match="No file variant is complete"):
        find_patients(tmp_path)


def test_double_folders_double_files_and_missing_masks_are_errors(tmp_path):
    full = (*KINDS, "tumor_segmentation")
    _touch(tmp_path / "a", "UCSF-PDGM-0001_nifti", full)
    _touch(tmp_path / "b", "UCSF-PDGM-0001", full)
    with pytest.raises(ExternalDataError, match="same patient"):
        find_patients(tmp_path)
    shutil.rmtree(tmp_path / "b")
    (tmp_path / "a/UCSF-PDGM-0001_nifti/UCSF-PDGM-0001_T1.nii").touch()        # T1.nii next to T1.nii.gz
    with pytest.raises(ExternalDataError, match="same kind of file"):
        find_patients(tmp_path)
    shutil.rmtree(tmp_path / "a")
    _touch(tmp_path, "UCSF-PDGM-0002", KINDS)
    with pytest.raises(ExternalDataError, match="tumor_segmentation"):
        find_patients(tmp_path)
    with pytest.raises(ExternalDataError, match="No UCSF-PDGM"):
        find_patients(tmp_path / "UCSF-PDGM-0002")


def test_metadata_ids_may_be_padded_differently_and_blank_means_no_id(tmp_path):
    path = _meta(tmp_path / "m.csv", ["UCSF-PDGM-004,BraTS2021_00097", "UCSF-PDGM-0005,", "UCSF-PDGM-006,nan",
                                      "UCSF-PDGM-0429_FU003d,"])
    assert read_brats21_ids(path) == {4: "BraTS2021_00097", 5: "", 6: ""}


@pytest.mark.parametrize("rows, header, message", [
    (["UCSF-PDGM-004,x"], "ID,Something", "BraTS21 ID"),
    (["UCSF-PDGM-004,"], "ID,BraTS21 ID", "cannot be told apart"),
    (["UCSF-PDGM-004,a", "UCSF-PDGM-0004,b"], "ID,BraTS21 ID", "two different"),
])
def test_unclear_metadata_is_refused(tmp_path, rows, header, message):
    with pytest.raises(ExternalDataError, match=message):
        read_brats21_ids(_meta(tmp_path / "m.csv", rows, header))


# ---- the whole run --------------------------------------------------------------------------
def test_groups_are_reported_apart_and_an_interrupted_run_continues(ucsf, tiny_checkpoint, tmp_path, monkeypatch):
    out, meta = tmp_path / "out", ucsf / "UCSF-PDGM-metadata.csv"
    measured = []
    real = external.measure_patient
    monkeypatch.setattr(external, "measure_patient", lambda case, seg: measured.append(case["case_id"]) or real(case, seg))

    part = run_external(ucsf, meta, tiny_checkpoint, out, max_hours=0.0)
    assert measured == [] and part["complete"] is False and part["num_waiting"] == 6
    run_external(ucsf, meta, tiny_checkpoint, out, limit=2)
    assert measured == ["UCSF-PDGM-0001", "UCSF-PDGM-0003"]               # the primary group comes first
    run_external(ucsf, meta, tiny_checkpoint, out, shard=(1, 2))
    summary = run_external(ucsf, meta, tiny_checkpoint, out, shard=(0, 2))
    assert sorted(measured) == [f"UCSF-PDGM-{i:04d}" for i in range(1, 7)]   # nobody twice
    assert summary["complete"] and "YARIM" not in format_summary(summary)

    assert summary["primary_group"] == "no_brats21_id" and summary["primary_metric"] == "dice_mean"
    assert summary["patients"]["no_brats21_id"] == ["UCSF-PDGM-0001", "UCSF-PDGM-0003", "UCSF-PDGM-0005"]
    rows = {r["case_id"]: r for r in csv.DictReader(open(out / "external_per_case.csv", newline=""))}
    assert len(rows) == 6
    own = [float(rows[i]["dice_mean"]) for i in summary["patients"]["no_brats21_id"]]
    assert summary["groups"]["no_brats21_id"]["dice_mean"]["mean"] == pytest.approx(np.mean(own))
    assert summary["groups"]["in_brats21"]["num_cases"] == 3
    assert float(rows["UCSF-PDGM-0001"]["dice_mean"]) == pytest.approx(
        np.mean([float(rows["UCSF-PDGM-0001"][f"dice_{r}"]) for r in ("TC", "WT", "ET")]))
    # In the fake patients the enhancing part really is brighter on T1c.
    assert summary["label_check"]["share_where_label_4_is_brighter_on_t1c"] == 1.0 and not summary["label_check"]["suspicious"]
    json.loads((out / "external_summary.json").read_text())


def test_swapped_labels_raise_the_alarm(ucsf, tiny_checkpoint, tmp_path):
    for path in ucsf.rglob("*_tumor_segmentation.nii.gz"):
        image = nib.load(path)
        data = np.asarray(image.dataobj)
        swapped = np.array([0, 1, 4, 3, 2], np.uint8)[data]          # 2 <-> 4
        nib.save(nib.Nifti1Image(swapped, image.affine), path)
    summary = run_external(ucsf, ucsf / "UCSF-PDGM-metadata.csv", tiny_checkpoint, tmp_path / "out")
    assert summary["label_check"]["suspicious"] and "etiket" in format_summary(summary)


def _change(path, change):
    image = nib.load(path)
    data, affine = change(np.asarray(image.dataobj).copy(), image.affine.copy())
    nib.save(nib.Nifti1Image(data, affine), path)


@pytest.mark.parametrize("kind, change, message", [
    ("tumor_segmentation", lambda d, a: (np.where(d == 4, 3, d).astype(np.uint8), a), "label values"),
    ("tumor_segmentation", lambda d, a: (d * 0, a), "empty"),
    ("T1c", lambda d, a: (d, a + np.diag([0, 0, 0.5, 0])), "same grid"),
    ("T1", lambda d, a: (d + 10, a), "skull"),
])
def test_an_unusable_patient_is_listed_with_the_reason_and_not_scored(ucsf, tiny_checkpoint, tmp_path, kind, change, message):
    path = ucsf / f"UCSF-PDGM-0003_nifti/UCSF-PDGM-0003_{kind}.nii.gz"
    good = path.read_bytes()
    _change(path, change)
    meta = ucsf / "UCSF-PDGM-metadata.csv"
    summary = run_external(ucsf, meta, tiny_checkpoint, tmp_path / "out", limit=2)
    assert [f["case_id"] for f in summary["failed"]] == ["UCSF-PDGM-0003"] and message in summary["failed"][0]["error"]
    assert summary["groups"]["no_brats21_id"]["num_cases"] == 1
    path.write_bytes(good)                                                   # repaired: it is tried again
    assert run_external(ucsf, meta, tiny_checkpoint, tmp_path / "out", limit=2)["failed"] == []


def test_a_data_set_that_fails_everywhere_stops_the_run(ucsf, tiny_checkpoint, tmp_path):
    for path in ucsf.rglob("*_tumor_segmentation.nii.gz"):
        _change(path, lambda d, a: ((d > 0).astype(np.uint8) * 7, a))
    for _ in range(2):                  # also when started again
        with pytest.raises(ExternalDataError, match="first 5 patients all failed"):
            run_external(ucsf, ucsf / "UCSF-PDGM-metadata.csv", tiny_checkpoint, tmp_path / "out")


def test_results_of_two_models_are_never_mixed(ucsf, tiny_checkpoint, tmp_path):
    from src.brats.model import load_checkpoint, save_checkpoint

    meta = ucsf / "UCSF-PDGM-metadata.csv"
    run_external(ucsf, meta, tiny_checkpoint, tmp_path / "out", limit=1)
    model, ckpt = load_checkpoint(tiny_checkpoint)
    save_checkpoint(tmp_path / "other.pt", model, {**ckpt["config"], "seed": 1})
    with pytest.raises(ExternalDataError, match="another model"):
        run_external(ucsf, meta, tmp_path / "other.pt", tmp_path / "out", limit=1)


def test_a_patient_without_metadata_stops_the_run(ucsf, tiny_checkpoint, tmp_path):
    meta = ucsf / "UCSF-PDGM-metadata.csv"
    meta.write_text("\n".join(meta.read_text().splitlines()[:-1]))
    with pytest.raises(ExternalDataError, match="group is unknown"):
        run_external(ucsf, meta, tiny_checkpoint, tmp_path / "out")
