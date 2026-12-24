"""Tests for the statistics over the held-out test patients."""

import json
from pathlib import Path

import numpy as np
import pytest

from src.brats.test_stats import test_stats as compute_stats      # renamed: pytest would collect "test_*"

RESULTS = Path(__file__).resolve().parents[1] / "results" / "segresnet_brats2020"


def test_published_results_give_the_reviewed_numbers():
    stats = compute_stats(RESULTS / "test_per_case.csv")
    assert stats["n"] == 55
    expected = {   # region: mean, 95 % interval, patients below 0.5 (checked independently by a reviewer)
        "TC": (0.825, (0.766, 0.877), 6),
        "WT": (0.910, (0.895, 0.923), 0),
        "ET": (0.719, (0.642, 0.789), 9),
    }
    for region, (mean, (low, high), below) in expected.items():
        r = stats["regions"][region]
        assert r["mean"] == pytest.approx(mean, abs=0.001)
        assert r["ci95"] == pytest.approx([low, high], abs=0.004)     # another random draw moves it slightly
        assert r["below_half"] == below
        assert len(r["values"]) == 55
    assert [stats["regions"][r]["hd95_undefined"] for r in ("TC", "WT", "ET")] == [0, 0, 3]
    assert stats["regions"]["ET"]["hd95_median"] == pytest.approx(3.0)


def test_statistics_match_the_summary_written_by_evaluate():
    stats = compute_stats(RESULTS / "test_per_case.csv")
    summary = json.loads((RESULTS / "test_summary.json").read_text())
    for region, r in stats["regions"].items():
        assert r["mean"] == pytest.approx(summary["dice"][region]["mean"])
        assert r["median"] == pytest.approx(summary["dice"][region]["median"])
        assert r["hd95_median"] == pytest.approx(summary["hd95"][region]["median"])
        assert r["hd95_undefined"] == summary["hd95"][region]["num_undefined"]


def test_the_result_never_changes_between_runs():
    a, b = (compute_stats(RESULTS / "test_per_case.csv") for _ in range(2))
    assert a == b
    json.dumps(a, allow_nan=False)
    assert isinstance(a["seed"], int)


def _csv(path, rows, header="case_id,dice_TC,dice_WT,dice_ET,hd95_TC,hd95_WT,hd95_ET"):
    path.write_text("\n".join([header, *rows]) + "\n")
    return path


def test_zero_and_undefined_values_are_counted(tmp_path):
    stats = compute_stats(_csv(tmp_path / "x.csv", ["a,1.0,0.9,0.0,1,2,nan", "b,0.4,0.9,0.0,3,2,nan"]))
    et = stats["regions"]["ET"]
    assert et["zero"] == 2 and et["below_half"] == 2 and et["values"] == [0.0, 0.0]
    assert et["hd95_median"] is None and et["hd95_undefined"] == 2
    assert stats["regions"]["TC"]["zero"] == 0 and stats["regions"]["TC"]["below_half"] == 1
    assert np.allclose(stats["regions"]["WT"]["ci95"], 0.9)


@pytest.mark.parametrize("rows", [[], ["a,nan,0.9,0.5,1,1,1"], ["a,1.2,0.9,0.5,1,1,1"], ["a,,0.9,0.5,1,1,1"]])
def test_a_broken_file_is_refused(tmp_path, rows):
    with pytest.raises(ValueError):
        compute_stats(_csv(tmp_path / "x.csv", rows))
    with pytest.raises(ValueError):
        compute_stats(_csv(tmp_path / "y.csv", ["a,1"], header="case_id,dice_TC"))


def test_model_json_names_the_published_weights():
    info = json.loads((RESULTS / "model.json").read_text(encoding="utf-8"))
    assert len(info["sha256"]) == 64 and info["file"] == "best_model.pt"
    weights = RESULTS.parents[1] / "models" / "best_model.pt"
    if not weights.is_file():
        pytest.skip("the weights are not part of the repository")
    import hashlib

    if weights.stat().st_size != info["size_bytes"]:
        pytest.skip("another model is installed here")
    assert hashlib.sha256(weights.read_bytes()).hexdigest() == info["sha256"]
