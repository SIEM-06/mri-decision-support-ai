"""One way to write numbers, so that the screen, the sentences and the PDF never show two different ones."""

import pytest

from backend import report
from backend.compare import _volume_change, compare_cases, percent_text, signed
from src.brats.analysis import summary_sentence
from src.brats.numbers import tr_number, tr_volume


@pytest.mark.parametrize("value, digits, expected", [
    # What the browser's toLocaleString("tr-TR") writes for the same numbers (checked with Node 22).
    (0.05, 1, "0,1"), (0.15, 1, "0,2"), (0.25, 1, "0,3"), (0.35, 1, "0,4"), (1.45, 1, "1,5"), (8.35, 1, "8,4"),
    (2.5, 0, "3"), (10.5, 0, "11"), (1.005, 2, "1,01"), (-2.5, 0, "-3"), (1234.56, 1, "1.234,6"), (0, 1, "0,0"),
])
def test_halves_are_rounded_away_from_zero_like_in_the_browser(value, digits, expected):
    assert tr_number(value, digits) == expected


def test_a_tiny_volume_is_not_written_as_zero():
    assert [tr_volume(v) for v in (0.0, 0.001, 0.0499, 0.05, 0.25)] == ["0,0", "<0,1", "<0,1", "0,1", "0,3"]


def test_every_text_rounds_the_same_way():
    assert signed(0.25) == "+0,3" and signed(-0.25) == "−0,3" and signed(0.04) == "0,0"
    assert percent_text(_volume_change(200.0, 205.0)) == "+%3"          # exactly 2.5 %
    assert percent_text(_volume_change(200.0, 195.0)) == "−%3"
    assert report._num(0.25) == "0,3" and report._num(None) == "–"
    assert report._size({"long": 10.5, "short": 2.5}) == "11 × 3 mm"
    analysis = {"has_tumor": True, "volumes_cm3": {"WT": 12.25, "TC": 0.25, "ET": 0.02}, "side": "left",
                "diameters_mm": {"long": 30.5, "short": 20.5, "slice_index": 7, "num_slices": 32},
                "crosses_midline": False, "lesions": [{}]}
    text = summary_sentence(analysis)
    assert "12,3 cm³" in text and "çekirdek 0,3 cm³" in text and "31 × 21 mm" in text


def test_the_comparison_sentence_does_not_call_a_tiny_volume_zero():
    def case(case_id, et):
        return {"id": case_id, "name": case_id, "status": "done", "patient": "P",
                "analysis": {"volumes_cm3": {"WT": 12.25, "TC": 5.0, "ET": et}, "diameters_mm": None}}

    sentence = compare_cases(case("a", 0.0), case("b", 0.02))["sentence"]
    assert "kontrast tutan 0,0 → <0,1 cm³ (yeni)" in sentence and "12,3 → 12,3" in sentence
