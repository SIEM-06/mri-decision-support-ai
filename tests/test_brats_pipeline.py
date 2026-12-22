"""End-to-end tests on the tiny fake dataset: train -> evaluate -> predict."""

import csv
import json
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("monai")
nib = pytest.importorskip("nibabel")

from src.brats.data import find_cases, load_split, save_split, split_cases  # noqa: E402
from src.brats.evaluate import evaluate  # noqa: E402
from src.brats.predict import predict_case  # noqa: E402
from src.brats.train import train  # noqa: E402

TINY = dict(roi_size=(32, 32, 32), init_filters=8, batch_size=2, num_workers=0, lr=1e-3)


@pytest.fixture(scope="module")
def trained(fake_brats_dir, tmp_path_factory):
    out = tmp_path_factory.mktemp("run")
    history = train(fake_brats_dir, out, epochs=4, **TINY)
    return out, history


def test_training_writes_checkpoints_split_and_history(trained):
    out, history = trained
    for name in ("best_model.pt", "last_model.pt", "split.json", "history.json"):
        assert (out / name).is_file(), name
    assert len(history["train_loss"]) == 4
    assert len(history["val_dice_mean"]) == 4
    assert all(0.0 <= d <= 1.0 for d in history["val_dice_mean"])
    assert json.loads((out / "history.json").read_text()) == history


def test_training_loss_goes_down(trained):
    _, history = trained
    assert history["train_loss"][-1] < history["train_loss"][0]


def test_training_never_touches_test_patients(trained):
    out, _ = trained
    split = load_split(out / "split.json")
    assert split["test"], "there must be held-out patients"
    assert not set(split["test"]) & (set(split["train"]) | set(split["val"]))


def test_training_respects_an_existing_split_file(fake_brats_dir, tmp_path):
    ids = [c["case_id"] for c in find_cases(fake_brats_dir)]
    split = split_cases(ids, seed=123)
    save_split(split, tmp_path / "split.json")
    train(fake_brats_dir, tmp_path, epochs=1, **TINY)
    assert load_split(tmp_path / "split.json") == split


def test_resume_continues_from_last_epoch(fake_brats_dir, tmp_path):
    train(fake_brats_dir, tmp_path, epochs=1, **TINY)
    history = train(fake_brats_dir, tmp_path, epochs=2, resume=True, **TINY)
    assert len(history["train_loss"]) == 2


def test_evaluate_scores_only_held_out_patients(trained, fake_brats_dir, tmp_path):
    out, _ = trained
    summary = evaluate(fake_brats_dir, out / "best_model.pt", out / "split.json", tmp_path, num_workers=0)

    with open(tmp_path / "test_per_case.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert sorted(r["case_id"] for r in rows) == load_split(out / "split.json")["test"]
    assert summary["num_cases"] == len(rows)
    for region in ("TC", "WT", "ET"):
        assert 0.0 <= summary["dice"][region]["mean"] <= 1.0
        assert 0.0 <= float(rows[0][f"dice_{region}"]) <= 1.0
        # HD95: every case is either a distance >= 0 or undefined (nan), and both are counted.
        hd = [float(r[f"hd95_{region}"]) for r in rows]
        assert all(math.isnan(v) or v >= 0 for v in hd)
        stats = summary["hd95"][region]
        assert stats["num_finite"] + stats["num_undefined"] == len(rows)
        assert stats["num_undefined"] == sum(math.isnan(v) for v in hd)
        # Predicted and true volume per patient, and the error summary built from them.
        errors = [float(r[f"pred_cm3_{region}"]) - float(r[f"true_cm3_{region}"]) for r in rows]
        assert summary["volume_error_cm3"][region]["mean_error"] == pytest.approx(sum(errors) / len(errors))
        assert all(float(r[f"true_cm3_{region}"]) > 0 for r in rows)
    assert list(rows[0])[:7] == ["case_id", "dice_TC", "dice_WT", "dice_ET", "hd95_TC", "hd95_WT", "hd95_ET"]
    assert summary["tta"] is False and summary["min_component_voxels"] == 0
    assert "hd95_convention" in summary
    assert json.loads((tmp_path / "test_summary.json").read_text()) == summary


def test_evaluate_records_tta_and_small_blob_removal_settings(trained, fake_brats_dir, tmp_path):
    out, _ = trained
    summary = evaluate(fake_brats_dir, out / "best_model.pt", out / "split.json", tmp_path,
                       num_workers=0, tta=True, min_component_voxels=20)
    assert summary["tta"] is True and summary["min_component_voxels"] == 20
    assert json.loads((tmp_path / "test_summary.json").read_text()) == summary


def test_predict_writes_mask_on_the_same_grid_as_the_scan(trained, fake_brats_dir, tmp_path):
    out, _ = trained
    case = find_cases(fake_brats_dir)[0]
    result = predict_case(out / "best_model.pt", case["image"], tmp_path / "pred.nii.gz")

    scan = nib.load(case["image"][0])
    pred = nib.load(tmp_path / "pred.nii.gz")
    assert pred.shape == scan.shape
    assert np.allclose(pred.affine, scan.affine)
    assert set(np.unique(np.asarray(pred.dataobj))) <= {0, 1, 2, 4}
    assert set(result["volumes_cm3"]) == {"TC", "WT", "ET"}
    volumes = result["volumes_cm3"]
    assert 0 <= volumes["ET"] <= volumes["TC"] <= volumes["WT"]  # regions are nested


def test_predict_with_tta_and_blob_removal_still_gives_nested_labels(trained, fake_brats_dir, tmp_path):
    out, _ = trained
    case = find_cases(fake_brats_dir)[0]
    result = predict_case(out / "best_model.pt", case["image"], tmp_path / "pred.nii.gz",
                          tta=True, min_component_voxels=50)
    labels = np.asarray(nib.load(tmp_path / "pred.nii.gz").dataobj)
    assert set(np.unique(labels)) <= {0, 1, 2, 4}
    volumes = result["volumes_cm3"]
    assert 0 <= volumes["ET"] <= volumes["TC"] <= volumes["WT"]


def test_predict_rejects_wrong_number_of_scans(trained, fake_brats_dir, tmp_path):
    out, _ = trained
    case = find_cases(fake_brats_dir)[0]
    with pytest.raises(ValueError, match="flair, t1, t1ce, t2"):
        predict_case(out / "best_model.pt", case["image"][:3], tmp_path / "pred.nii.gz")


def test_training_stops_cleanly_when_time_budget_is_used_up(fake_brats_dir, tmp_path):
    # Kaggle kills sessions at a hard limit; training must stop by itself before that.
    history = train(fake_brats_dir, tmp_path, epochs=5, max_hours=1e-9, **TINY)
    assert len(history["train_loss"]) == 1          # finished the running epoch, then stopped
    assert (tmp_path / "last_model.pt").is_file()   # and left a checkpoint to resume from
