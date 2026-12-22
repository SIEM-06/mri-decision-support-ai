"""Tests for the model card generator: real numbers in, nothing made up."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from src.brats.model_card import ModelCardError, build_model_card, write_model_card

# Tiny fake files. The numbers are arbitrary test values, not results.
SUMMARY = {
    "subset": "test",
    "num_cases": 3,
    "checkpoint": "runs/x/best_model.pt",
    "checkpoint_epoch": 2,
    "tta": False,
    "min_component_voxels": 0,
    "dice": {
        "TC": {"mean": 0.1234, "median": 0.2345, "std": 0.1, "min": 0.0111},
        "WT": {"mean": 0.3456, "median": 0.4567, "std": 0.1, "min": 0.0222},
        "ET": {"mean": 0.5678, "median": 0.6789, "std": 0.1, "min": 0.0333},
    },
    "hd95": {
        "TC": {"mean": 11.11, "median": 12.12, "min": 1.5, "max": 20.25, "num_finite": 3, "num_undefined": 0},
        "WT": {"mean": 13.13, "median": 14.14, "min": 2.5, "max": 30.75, "num_finite": 2, "num_undefined": 1},
        "ET": {"mean": None, "median": None, "min": None, "max": None, "num_finite": 0, "num_undefined": 3},
    },
}
HISTORY = {"train_loss": [0.9, 0.8, 0.7], "val_dice_mean": [0.1, 0.3, 0.2]}
SPLIT = {"train": ["a", "b", "c", "d"], "val": ["e"], "test": ["f", "g", "h"]}


@pytest.fixture
def files(tmp_path):
    (tmp_path / "eval").mkdir()
    (tmp_path / "eval" / "test_summary.json").write_text(json.dumps(SUMMARY))
    (tmp_path / "history.json").write_text(json.dumps(HISTORY))
    (tmp_path / "split.json").write_text(json.dumps(SPLIT))
    return tmp_path


def test_card_copies_numbers_from_the_files(files):
    out = write_model_card(files / "eval" / "test_summary.json", files / "history.json",
                           files / "MODEL_KARTI.md", dataset="Sahte veri")
    text = out.read_text(encoding="utf-8")
    for number in ("0.1234", "0.2345", "0.0111", "0.6789", "11.11", "30.75"):
        assert number in text
    assert "3 test hastasında" in text
    assert "8 hasta = 4 eğitim (train) / 1 doğrulama (val) / 3 test" in text   # split.json found next to history
    assert "Tamamlanan epoch sayısı (`history.json`): 3" in text
    assert "2. epoch sonundaki ağırlıklar (doğrulama" in text and "0.3000" in text      # best val Dice from history
    assert "Veri seti: Sahte veri" in text


def test_card_states_limits_and_that_it_is_not_a_medical_device(files):
    text = build_model_card(SUMMARY, HISTORY, SPLIT)
    assert "Tıbbi cihaz değildir" in text
    assert "glioma" in text and "BraTS" in text and "DICOM" in text


def test_undefined_hd95_is_shown_as_missing_not_as_a_number():
    text = build_model_card(SUMMARY, HISTORY, SPLIT)
    et_row = next(line for line in text.splitlines() if line.startswith("| Kontrast tutan tümör (ET) | yok"))
    assert et_row.endswith("| 3 |")       # three undefined cases, counted


def test_summary_without_hd95_says_so_instead_of_inventing_values():
    old = {k: v for k, v in SUMMARY.items() if k != "hd95"}
    text = build_model_card(old, HISTORY, None)
    assert "HD95 yok" in text
    assert "split.json` verilmedi" in text
    assert "Veri seti: belirtilmedi" in text


@pytest.mark.parametrize("missing", ["eval/test_summary.json", "history.json"])
def test_missing_file_is_refused_and_nothing_is_written(files, missing):
    (files / missing).unlink()
    with pytest.raises(ModelCardError, match="not found"):
        write_model_card(files / "eval" / "test_summary.json", files / "history.json", files / "card.md")
    assert not (files / "card.md").exists()


def test_explicit_split_path_that_does_not_exist_is_refused(files):
    with pytest.raises(ModelCardError, match="Split file not found"):
        write_model_card(files / "eval" / "test_summary.json", files / "history.json", files / "card.md",
                         split_path=files / "nope.json")


@pytest.mark.parametrize(
    "broken",
    [
        {**SUMMARY, "subset": "val"},                                     # not the held-out test set
        {**SUMMARY, "num_cases": 0},
        {**SUMMARY, "dice": {"TC": SUMMARY["dice"]["TC"]}},               # regions missing
        {**SUMMARY, "dice": {**SUMMARY["dice"], "WT": {"mean": None, "median": 0.1, "min": 0.1}}},
    ],
)
def test_incomplete_summary_is_refused(broken):
    with pytest.raises(ModelCardError):
        build_model_card(broken, HISTORY, SPLIT)


def test_history_without_epochs_is_refused():
    with pytest.raises(ModelCardError, match="no finished epochs"):
        build_model_card(SUMMARY, {"train_loss": []}, SPLIT)


def test_command_line_refuses_with_a_clear_message(tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "src.brats.model_card", "--summary", str(tmp_path / "x.json"),
         "--history", str(tmp_path / "h.json"), "--out", str(tmp_path / "card.md")],
        capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1],
    )
    assert result.returncode != 0
    assert "Model card NOT written" in result.stderr
    assert not (tmp_path / "card.md").exists()


# ---- per-patient file and model.json ------------------------------------------
PER_CASE = """case_id,dice_TC,dice_WT,dice_ET,hd95_TC,hd95_WT,hd95_ET
f,0.1,0.3,0.5678,1,2,nan
g,0.1234,0.4,0.6678,1,2,nan
h,0.1468,0.3368,0.4678,1,2,nan
"""


def test_card_adds_spread_and_poor_results_from_the_per_patient_file(files):
    (files / "eval" / "test_per_case.csv").write_text(PER_CASE)
    (files / "eval" / "model.json").write_text(json.dumps({"sha256": "abc123", "dataset": "Set X", "dataset_note": "Not Y."}))
    text = write_model_card(files / "eval" / "test_summary.json", files / "history.json",
                            files / "card.md").read_text(encoding="utf-8")
    assert "%95 güven aralığı" in text and "tek bir hastadaki sonucun güveni değildir" in text
    tc_row = next(line for line in text.splitlines() if line.startswith("| Tümör çekirdeği (TC) | 0.123 |"))
    assert "3 / 3 hasta" in tc_row
    assert "abc123" in text and "Veri seti: Set X" in text and "Not Y." in text


def test_card_says_when_undefined_hd95_values_make_the_average_look_better():
    text = build_model_card(SUMMARY, HISTORY, SPLIT)
    assert "Dikkat:** Tüm tümör (WT) için HD95 ortalaması ve medyanı 3 hastanın 2 tanesinden" in text
    assert "Dikkat:** Tümör çekirdeği" not in text


def test_per_patient_file_of_another_evaluation_is_refused(files):
    (files / "eval" / "test_per_case.csv").write_text(PER_CASE.replace("0.1234", "0.9"))
    with pytest.raises(ModelCardError, match="different evaluations"):
        write_model_card(files / "eval" / "test_summary.json", files / "history.json", files / "card.md")


def test_the_card_in_the_repository_is_up_to_date(tmp_path):
    root = Path(__file__).resolve().parents[1]
    results = root / "results" / "segresnet_brats2020"
    fresh = write_model_card(results / "test_summary.json", results / "history.json", tmp_path / "card.md")
    assert fresh.read_text(encoding="utf-8") == (root / "docs" / "MODEL_KARTI.md").read_text(encoding="utf-8")
