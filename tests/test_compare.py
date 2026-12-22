"""Tests for the cautions, corrected measurements and model identity in a comparison."""

import pytest

from backend.compare import compare_cases


def _case(case_id, wt=20.0, tc=10.0, et=5.0, side="left", sha=None, name="best_model.pt", corrected=None, lesions=1,
          patient="Hasta 7"):
    def analysis(volumes, side):
        return {"has_tumor": True, "volumes_cm3": volumes, "side": side,
                "diameters_mm": {"long": 30.0, "short": 20.0}, "lesions": [{}] * lesions}

    case = {"id": case_id, "name": case_id, "status": "done", "study_date": None, "patient": patient,
            "model": {"name": name}, "analysis": analysis({"WT": wt, "TC": tc, "ET": et}, side)}
    if sha:
        case["provenance"] = {"model_sha256": sha}
    if corrected:
        case["correction"] = {"analysis": analysis(corrected, side), "summary": "x"}
    return case


def _codes(result):
    return [c["code"] for c in result["cautions"]]


def test_a_clear_change_with_the_same_model_needs_no_caution():
    result = compare_cases(_case("a", sha="1"), _case("b", 40.0, 20.0, 10.0, sha="1"))
    assert result["cautions"] == [] and result["same_model"] is True


def test_corrected_measurements_are_used_and_their_source_is_shown():
    later = _case("b", 40.0, 20.0, 10.0, corrected={"WT": 60.0, "TC": 30.0, "ET": 15.0})
    result = compare_cases(_case("a"), later)
    assert result["volumes_cm3"]["WT"]["after"] == 60.0
    assert result["earlier"]["source"] == "model" and result["later"]["source"] == "corrected"
    assert _codes(result) == ["source_differs"]


def test_a_changed_side_is_pointed_out():
    result = compare_cases(_case("a", side="left"), _case("b", 40.0, 20.0, 10.0, side="right"))
    assert _codes(result) == ["side_changed"]
    message = result["cautions"][0]["message"]
    assert "sol" in message and "sağ" in message
    assert _codes(compare_cases(_case("a", side=None), _case("b", 40.0, 20.0, 10.0))) == []


@pytest.mark.parametrize("a, b, expected", [
    (dict(sha="1"), dict(sha="1"), True),
    (dict(sha="1"), dict(sha="2"), False),                        # same file name, other weights
    (dict(sha="1", name="best_model.pt"), dict(sha="1", name="kopya.pt"), True),
    (dict(), dict(), None),                                          # every model is called best_model.pt
    (dict(sha="1"), dict(), None),
    (dict(name="demo_model.pt"), dict(), False),
    (dict(name=None), dict(), None),
])
def test_same_model_is_decided_by_the_weights(a, b, expected):
    result = compare_cases(_case("a", **a), _case("b", 40.0, 20.0, 10.0, **b))
    assert result["same_model"] is expected
    assert _codes(result) == (["model_differs"] if expected is False else [])


def test_small_changes_are_marked_as_possible_model_variation():
    result = compare_cases(_case("a"), _case("b", 22.0, 20.0, 4.5))        # +10 %, +100 %, -10 %
    assert _codes(result) == ["small_change"]
    message = result["cautions"][0]["message"]
    assert "Küçük fark: tüm tümör, kontrast tutan (" in message
    # The core and enhancing volumes vary more between mirrored copies of one scan.
    assert "Küçük fark: çekirdek (" in compare_cases(_case("a"), _case("b", 26.0, 13.0, 10.0))["cautions"][0]["message"]
    assert "klinik" in message          # says that the limit is not a clinical one


def test_a_tiny_new_region_is_a_small_change_but_no_change_is_not():
    assert _codes(compare_cases(_case("a", et=0.0), _case("b", 40.0, 20.0, 0.04))) == ["small_change"]
    assert _codes(compare_cases(_case("a", et=0.0), _case("b", 40.0, 20.0, 0.0))) == []
    assert _codes(compare_cases(_case("a", et=0.0), _case("b", 40.0, 20.0, 3.0))) == []


def test_model_cautions_do_not_apply_when_a_person_drew_both_masks():
    hand = {"WT": 20.0, "TC": 10.0, "ET": 5.0}
    result = compare_cases(_case("a", sha="1", corrected=hand),
                           _case("b", sha="2", corrected=hand | {"WT": 21.0}))
    assert result["cautions"] == [] and result["same_model"] is False


def test_no_diameter_difference_between_an_old_and_a_new_way_of_measuring():
    old = _case("a")
    del old["analysis"]["lesions"]            # saved before foci were measured one by one
    result = compare_cases(old, _case("b", 40.0, 20.0, 10.0))
    assert result["diameters_mm"]["before"] and result["diameters_mm"]["change"] is None
    assert "çap" not in result["sentence"]


@pytest.mark.parametrize("a, b, code", [
    ("Hasta 7", "Hasta 7", None),
    ("Hasta 7", "Hasta 8", "patient_differs"),
    ("Hasta 7", None, "patient_unknown"),
    (None, "Hasta 7", "patient_unknown"),
    (None, None, "patient_unknown"),
])
def test_two_different_or_unnamed_patients_are_pointed_out(a, b, code):
    result = compare_cases(_case("a", patient=a), _case("b", 40.0, 20.0, 10.0, patient=b))
    assert _codes(result) == ([code] if code else [])
    if code:
        assert "aynı hasta" in result["cautions"][0]["message"]


def test_the_patient_caution_comes_first_and_does_not_depend_on_who_drew_the_mask():
    hand = {"WT": 20.0, "TC": 10.0, "ET": 5.0}
    result = compare_cases(_case("a", corrected=hand, side="left"),
                           _case("b", corrected=hand, side="right", patient="Hasta 8"))
    assert _codes(result) == ["patient_differs", "side_changed"]


@pytest.mark.parametrize("before, after, expected", [
    ("left", "right", "önceki çalışmada sol, sonrakinde sağ tarafta"),
    ("right", "left", "önceki çalışmada sağ, sonrakinde sol tarafta"),
])
def test_the_side_caution_names_the_right_sides(before, after, expected):
    result = compare_cases(_case("a", side=before), _case("b", 40.0, 20.0, 10.0, side=after))
    assert expected in result["cautions"][0]["message"]
