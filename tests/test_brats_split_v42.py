"""Version 4.2: which patients moved to validation, and how often the others are shown."""

import json
import runpy
from pathlib import Path

import pytest

from src.brats.data import load_split
from src.brats.split_v4 import SplitError
from src.brats.split_v42 import et_kind, move_to_validation, repeats

ROOT = Path(__file__).resolve().parents[1]
OLD, NEW = (load_split(ROOT / f"results/{name}/split.json") for name in ("v4_veri", "v42_veri"))


def test_only_training_patients_moved_and_only_to_validation():
    assert sorted(NEW["test"]) == sorted(OLD["test"])
    assert set(OLD["val"]) < set(NEW["val"]) and len(NEW["val"]) == len(OLD["val"]) + 10
    assert set(NEW["train"]) | (set(NEW["val"]) - set(OLD["val"])) == set(OLD["train"])
    assert not set(NEW["train"]) & (set(NEW["val"]) | set(NEW["test"]))


def test_repetition_is_only_for_training_patients():
    times = json.loads((ROOT / "results/v42_veri/repeat.json").read_text())
    assert set(times) <= set(NEW["train"]) and set(times.values()) == {2, 3, 6}


def test_rules():
    assert [et_kind(v) for v in (0, 49, 50, 1499, 1500)] == ["none", "tiny", "small", "small", "large"]
    grades = {"a": "2", "b": "3", "c": "4", "d": "4", "e": "2"}
    et = {"a": 0, "b": 900, "c": 900, "d": 9000, "e": 10}
    assert repeats(list(grades), grades, et) == {"a": 2, "b": 6, "c": 3, "e": 2}
    with pytest.raises(SplitError):
        move_to_validation({"train": list(grades), "val": [], "test": []}, grades, et)


def test_the_training_script_changes_the_v4_notebook_where_it_should():
    script = runpy.run_path(str(ROOT / "notebooks/kaggle_egitim_v42.py"))
    code = script["cells"](ROOT / "notebooks/kaggle_egitim_v4.ipynb")
    for source in code:
        compile(source, "cell", "exec")
    text = "\n".join(code)
    assert "results/v42_veri/split.json" in text and "results/v4_veri" not in text and "FIT_HOURS = 11.5" in text
