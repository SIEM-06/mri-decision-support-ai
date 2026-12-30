import csv
import json
from pathlib import Path

from src.brats.v42_verdict import verdict_v42

ROOT = Path(__file__).resolve().parents[1] / "results/segresnet_v4"


def _row(true, dice, pred):
    return {"true_cm3_ET": true, "dice_ET": dice, "pred_cm3_ET": pred}


def test_all_six_conditions_are_needed():
    first = {"ships": True, "conditions": {"1": {"passed": True}}}
    grades = {1: "2", 2: "3", 3: "4"}
    rows = {"UCSF-PDGM-0001": _row(1, 0.5, 1), "UCSF-PDGM-0002": _row(0, 1, 0), "UCSF-PDGM-0003": _row(1, 0, 0)}
    assert verdict_v42(first, rows, grades)["ships"]
    assert not verdict_v42(first, {**rows, "UCSF-PDGM-0001": _row(1, 0.4, 1)}, grades)["ships"]
    assert not verdict_v42({**first, "conditions": {"1": {"passed": False}}}, rows, grades)["ships"]


def test_v4_itself_would_still_fail():
    first = json.loads((ROOT / "karar.json").read_text(encoding="utf-8"))
    with (ROOT / "ucsf/v4/external_per_case.csv").open(encoding="utf-8") as f:
        rows = {r["case_id"]: r for r in csv.DictReader(f)}
    grades = {int(i.rsplit("-", 1)[1]): "2" for i in rows}      # the real grades are not in the repository
    assert not verdict_v42(first, rows, grades)["ships"]
