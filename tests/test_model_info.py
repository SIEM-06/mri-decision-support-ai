"""Tests for what backend.model_info reports from test_summary.json."""

import json
import shutil

import pytest

pytest.importorskip("torch")

from backend.model_info import describe_model  # noqa: E402

DICE = {r: {"mean": v} for r, v in (("TC", 0.81), ("WT", 0.9), ("ET", 0.76))}   # illustrative values


@pytest.fixture
def models_dir(tiny_checkpoint, tmp_path):
    folder = tmp_path / "models"
    folder.mkdir()
    shutil.copy(tiny_checkpoint, folder / "best_model.pt")
    return folder


def test_no_model_reports_every_key_as_empty(tmp_path):
    info = describe_model(tmp_path)
    assert info["available"] is False
    assert info["test_dice"] is None and info["test_hd95"] is None


def test_old_summary_without_hd95_still_gives_dice(models_dir):
    (models_dir / "test_summary.json").write_text(json.dumps({"num_cases": 55, "dice": DICE}))
    info = describe_model(models_dir)
    assert info["test_dice"] == {"TC": 0.81, "WT": 0.9, "ET": 0.76}
    assert info["test_hd95"] is None


def test_new_summary_exposes_hd95_means_and_keeps_undefined_as_none(models_dir):
    hd95 = {"TC": {"mean": 6.5}, "WT": {"mean": 4.25}, "ET": {"mean": None}}
    (models_dir / "test_summary.json").write_text(json.dumps({"num_cases": 3, "dice": DICE, "hd95": hd95}))
    info = describe_model(models_dir)
    assert info["test_hd95"] == {"TC": 6.5, "WT": 4.25, "ET": None}
    assert info["test_cases"] == 3


def test_broken_hd95_section_is_ignored_not_crashing(models_dir):
    (models_dir / "test_summary.json").write_text(json.dumps({"num_cases": 3, "dice": DICE, "hd95": [1, 2]}))
    info = describe_model(models_dir)
    assert info["test_dice"] is not None and info["test_hd95"] is None


# ---- how the PDF shows HD95 next to the test Dice -------------------------------
from backend.report import hd95_line  # noqa: E402


def test_report_hd95_line_uses_turkish_decimals_and_says_yok_for_undefined():
    assert hd95_line({"TC": 6.5, "WT": 4.31, "ET": None}) == "Ortalama HD95 (mm): WT 4,3 · TC 6,5 · ET yok"


@pytest.mark.parametrize("hd95", [None, {}, {"TC": None, "WT": None, "ET": None}, [1, 2]])
def test_report_hd95_line_is_left_out_when_there_is_nothing_to_show(hd95):
    assert hd95_line(hd95) is None
