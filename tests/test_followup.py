"""Tests for follow-up work: metadata, comparison, input quality warnings, deleting cases."""

import json
import shutil
import threading
import time

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("monai")
nib = pytest.importorskip("nibabel")
from fastapi.testclient import TestClient  # noqa: E402

from backend.app import create_app  # noqa: E402
from backend.compare import CompareError, compare_cases, order_pair  # noqa: E402
from src.brats.data import MODALITIES, find_cases  # noqa: E402


# ---- fixtures ---------------------------------------------------------------
def _make_client(tiny_checkpoint, tmp_path, background=False):
    models = tmp_path / "models"
    models.mkdir(exist_ok=True)
    shutil.copy(tiny_checkpoint, models / "best_model.pt")
    return TestClient(create_app(cases_dir=tmp_path / "cases", models_dir=models, background=background))


@pytest.fixture
def client(tiny_checkpoint, tmp_path):
    return _make_client(tiny_checkpoint, tmp_path)


def _files(paths):
    return {m: (f"{m}.nii.gz", open(p, "rb"), "application/gzip") for m, p in zip(MODALITIES, paths)}


def _upload(client, paths, **form):
    response = client.post("/api/cases", data=form, files=_files(paths))
    assert response.status_code == 201, response.text
    return response.json()


@pytest.fixture
def two_cases(client, fake_brats_dir):
    cases = find_cases(fake_brats_dir)
    first = _upload(client, cases[0]["image"], name="İlk", patient="Hasta 7", study_date="2026-01-10")
    second = _upload(client, cases[1]["image"], name="Kontrol", patient="Hasta 7", study_date="2026-02-21")
    return first["id"], second["id"]


def _done_case(case_id, volumes, diameters=None, study_date=None, model="best_model.pt"):
    """A finished case dict with chosen numbers, for testing the comparison maths."""
    return {
        "id": case_id, "name": case_id, "status": "done", "patient": None, "study_date": study_date,
        "model": {"name": model},
        "analysis": {"volumes_cm3": volumes, "diameters_mm": diameters},
    }


# ---- comparison maths (no server) ------------------------------------------
def test_compare_reports_absolute_and_percent_change():
    a = _done_case("a", {"WT": 12.3, "TC": 5.0, "ET": 2.0}, {"long": 40.0, "short": 30.0}, "2026-01-01")
    b = _done_case("b", {"WT": 9.84, "TC": 5.0, "ET": 3.0}, {"long": 35.0, "short": 31.0}, "2026-02-12")
    result = compare_cases(a, b)
    wt = result["volumes_cm3"]["WT"]
    assert wt["before"] == 12.3 and wt["after"] == 9.84
    assert wt["change"] == pytest.approx(-2.46)
    assert wt["percent"] == pytest.approx(-20.0)
    assert result["volumes_cm3"]["ET"]["percent"] == pytest.approx(50.0)
    assert result["diameters_mm"]["change"] == {"long": pytest.approx(-5.0), "short": pytest.approx(1.0)}
    assert result["days"] == 42
    assert result["sentence"].startswith("Önceki çalışmaya göre (42 gün) tüm tümör hacmi 12,3 → 9,8 cm³ (−%20)")
    assert "kontrast tutan 2,0 → 3,0 cm³ (+%50)" in result["sentence"]
    assert "hizalanmadı" in result["note"]


def test_zero_baseline_has_no_percent_and_is_called_new():
    a = _done_case("a", {"WT": 4.0, "TC": 1.0, "ET": 0.0}, {"long": 20.0, "short": 10.0})
    b = _done_case("b", {"WT": 5.0, "TC": 1.0, "ET": 0.7}, {"long": 22.0, "short": 11.0})
    et = compare_cases(a, b)["volumes_cm3"]["ET"]
    assert et["percent"] is None and et["note"] == "yeni"
    assert et["change"] == pytest.approx(0.7)
    assert "kontrast tutan 0,0 → 0,7 cm³ (yeni)" in compare_cases(a, b)["sentence"]


def test_region_absent_in_both_scans_is_said_plainly():
    a = _done_case("a", {"WT": 0.0, "TC": 0.0, "ET": 0.0})
    b = _done_case("b", {"WT": 0.0, "TC": 0.0, "ET": 0.0})
    result = compare_cases(a, b)
    assert result["volumes_cm3"]["WT"] == {"before": 0.0, "after": 0.0, "change": 0.0, "percent": None, "note": "yok"}
    assert result["diameters_mm"] == {"before": None, "after": None, "change": None}
    assert "iki çalışmada da işaretlenmedi" in result["sentence"]


def test_missing_dates_mean_no_interval():
    a = _done_case("a", {"WT": 1.0, "TC": 1.0, "ET": 1.0}, study_date="2026-01-01")
    b = _done_case("b", {"WT": 1.0, "TC": 1.0, "ET": 1.0})
    result = compare_cases(a, b)
    assert result["days"] is None
    assert result["sentence"].startswith("Önceki çalışmaya göre tüm tümör")


def test_compare_refuses_wrong_date_order_and_unfinished_cases():
    a = _done_case("a", {"WT": 1.0, "TC": 1.0, "ET": 1.0}, study_date="2026-03-01")
    b = _done_case("b", {"WT": 1.0, "TC": 1.0, "ET": 1.0}, study_date="2026-01-01")
    with pytest.raises(CompareError):
        compare_cases(a, b)
    with pytest.raises(CompareError):
        compare_cases(a | {"status": "running"}, b | {"study_date": None})


def test_order_pair_uses_dates_when_both_are_known():
    old = _done_case("old", {}, study_date="2025-12-01")
    new = _done_case("new", {}, study_date="2026-01-01")
    assert order_pair(old, new) == (old, new)          # open case is the older one
    assert order_pair(new, old) == (old, new)
    undated = _done_case("x", {})
    assert order_pair(undated, old) == (old, undated)  # no dates: the other case is the earlier one


# ---- comparison over HTTP ----------------------------------------------------
def test_compare_endpoint_returns_both_sides(client, two_cases):
    first, second = two_cases
    result = client.get("/api/compare", params={"a": first, "b": second}).json()
    assert result["earlier"]["id"] == first and result["later"]["id"] == second
    assert result["earlier"]["patient"] == "Hasta 7"
    assert result["days"] == 42
    assert set(result["volumes_cm3"]) == {"TC", "WT", "ET"}
    assert result["sentence"].startswith("Önceki çalışmaya göre (42 gün)")


def test_compare_endpoint_refuses_a_case_that_is_not_done(client, two_cases, fake_brats_dir, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("bozuk")

    monkeypatch.setattr("backend.cases.predict_case", boom)
    failed = _upload(client, find_cases(fake_brats_dir)[2]["image"])["id"]
    response = client.get("/api/compare", params={"a": two_cases[0], "b": failed})
    assert response.status_code == 400
    assert "tamamlanmamış" in response.json()["detail"]
    assert client.get("/api/compare", params={"a": two_cases[0], "b": "yok-boyle"}).status_code == 404


def test_report_with_compare_adds_the_comparison(client, two_cases, monkeypatch):
    import backend.app as app_module

    seen = {}
    real = app_module.build_report

    def spy(case, case_dir, comparison=None, change=None, other=None):
        seen["comparison"] = comparison
        return real(case, case_dir, comparison=comparison, change=change, other=other)

    monkeypatch.setattr(app_module, "build_report", spy)
    first, second = two_cases
    plain = client.get(f"/api/cases/{second}/report.pdf")
    # Asked from the earlier case: the dates still decide which one is the baseline.
    response = client.get(f"/api/cases/{first}/report.pdf", params={"compare": second})
    assert response.status_code == 200 and response.content.startswith(b"%PDF")
    assert seen["comparison"]["earlier"]["id"] == first
    assert seen["comparison"]["later"]["id"] == second
    assert len(response.content) > len(plain.content) * 0.8   # a full report, not an error page
    assert client.get(f"/api/cases/{first}/report.pdf", params={"compare": first}).status_code == 400


# ---- metadata -----------------------------------------------------------------
def test_metadata_is_stored_at_upload_and_editable(client, two_cases):
    first, _ = two_cases
    case = client.get(f"/api/cases/{first}").json()
    assert case["patient"] == "Hasta 7" and case["study_date"] == "2026-01-10"

    response = client.patch(f"/api/cases/{first}", json={"study_date": "2026-01-11"})
    assert response.status_code == 200
    assert response.json()["study_date"] == "2026-01-11"
    assert response.json()["patient"] == "Hasta 7"          # untouched field stays

    client.patch(f"/api/cases/{first}", json={"patient": "  ", "study_date": None})
    case = client.get(f"/api/cases/{first}").json()
    assert case["patient"] is None and case["study_date"] is None
    listed = {c["id"]: c for c in client.get("/api/cases").json()}
    assert listed[first]["patient"] is None and "study_date" in listed[first]


@pytest.mark.parametrize("body", [
    {"study_date": "2026-02-30"},       # no such day
    {"study_date": "10.01.2026"},       # Turkish display format is not the API format
    {"study_date": "20260110"},
    {"patient": "x" * 81},
])
def test_patch_rejects_invalid_metadata(client, two_cases, body):
    response = client.patch(f"/api/cases/{two_cases[0]}", json=body)
    assert response.status_code == 400
    assert client.get(f"/api/cases/{two_cases[0]}").json()["study_date"] == "2026-01-10"


def test_patch_rejects_unknown_fields_and_unknown_cases(client, two_cases):
    assert client.patch(f"/api/cases/{two_cases[0]}", json={"status": "done"}).status_code == 422
    assert client.patch("/api/cases/yok-boyle", json={"patient": "a"}).status_code == 404


def test_upload_with_an_invalid_date_creates_nothing(client, fake_brats_dir):
    response = client.post("/api/cases", data={"study_date": "dün"}, files=_files(find_cases(fake_brats_dir)[0]["image"]))
    assert response.status_code == 400
    assert client.get("/api/cases").json() == []


def test_old_case_files_without_new_keys_still_load(client, tmp_path):
    folder = tmp_path / "cases" / "20250101-120000-abc123"
    folder.mkdir(parents=True)
    old = {"id": folder.name, "name": "Eski", "status": "failed", "created_at": "2025-01-01T12:00:00",
           "shape": [8, 8, 8], "error": "x", "analysis": None, "summary": None, "review": None, "model": None}
    (folder / "case.json").write_text(json.dumps(old), encoding="utf-8")
    case = client.get(f"/api/cases/{folder.name}").json()
    assert case["patient"] is None and case["study_date"] is None and case["warnings"] == []
    assert client.get("/api/cases").json()[0]["patient"] is None
    assert client.patch(f"/api/cases/{folder.name}", json={"patient": "P"}).json()["patient"] == "P"


# ---- input quality warnings ------------------------------------------------------
def _variant(fake_brats_dir, tmp_path, change):
    """Copy the first fake case, letting ``change(modality, data, affine)`` edit each sequence."""
    out = []
    for modality, path in zip(MODALITIES, find_cases(fake_brats_dir)[0]["image"]):
        image = nib.load(path)
        data, affine = change(modality, np.asarray(image.dataobj).copy(), image.affine.copy())
        target = tmp_path / f"v_{modality}.nii.gz"
        nib.save(nib.Nifti1Image(data, affine), target)
        out.append(target)
    return out


def _codes(case):
    return {w["code"]: w["level"] for w in case["warnings"]}


def test_clean_brats_like_input_only_warns_about_the_small_test_grid(client, fake_brats_dir):
    case = _upload(client, find_cases(fake_brats_dir)[0]["image"])
    assert _codes(case) == {"shape": "warn"}      # fake volumes are 32³, not 240×240×155
    assert case["status"] == "done"               # warnings never stop the analysis


def test_quality_warnings_for_spacing_and_empty_sequence(client, fake_brats_dir, tmp_path):
    def change(modality, data, affine):
        affine = affine @ np.diag([1.0, 1.0, 5.0, 1.0])      # 5 mm slices
        if modality == "t2":
            data[:] = 0
        return data, affine

    case = _upload(client, _variant(fake_brats_dir, tmp_path, change))
    codes = _codes(case)
    assert codes["spacing"] == "warn" and codes["empty"] == "strong"
    assert "affine_mismatch" not in codes            # all four moved together
    assert sum(w["code"] == "spacing" for w in case["warnings"]) == 1   # grouped, not repeated
    assert "5 mm" in next(w["message"] for w in case["warnings"] if w["code"] == "spacing")

    def ras(modality, data, affine):
        return data, np.diag([1.0, 1.0, 1.0, 1.0])
    # Orientation is handled before the model runs (tests/test_brats_orientation.py), so it needs no warning.
    assert _codes(_upload(client, _variant(fake_brats_dir, tmp_path, ras))) == {"shape": "warn"}


def test_differing_affines_with_the_same_shape_is_a_strong_warning(client, fake_brats_dir, tmp_path):
    def shift_t1ce(modality, data, affine):
        if modality == "t1ce":
            affine[:3, 3] += [4.0, 0.0, 0.0]
        return data, affine

    case = _upload(client, _variant(fake_brats_dir, tmp_path, shift_t1ce))
    warning = next(w for w in case["warnings"] if w["code"] == "affine_mismatch")
    assert warning["level"] == "strong" and "T1ce" in warning["message"]


def test_near_constant_sequence_is_flagged(client, fake_brats_dir, tmp_path):
    def flat_flair(modality, data, affine):
        if modality == "flair":
            data = np.full(data.shape, 500.0, dtype=np.float32)
            data[0, 0, 0] = 501.0
        return data, affine

    assert _codes(_upload(client, _variant(fake_brats_dir, tmp_path, flat_flair)))["constant"] == "strong"


def test_report_lists_input_warnings(client, fake_brats_dir):
    case = _upload(client, find_cases(fake_brats_dir)[0]["image"])
    response = client.get(f"/api/cases/{case['id']}/report.pdf")
    assert response.status_code == 200 and response.content.startswith(b"%PDF")


# ---- deleting ------------------------------------------------------------------
def test_delete_removes_the_case_folder(client, two_cases, tmp_path):
    first, second = two_cases
    assert client.delete(f"/api/cases/{first}").status_code == 204
    assert not (tmp_path / "cases" / first).exists()
    assert client.get(f"/api/cases/{first}").status_code == 404
    assert [c["id"] for c in client.get("/api/cases").json()] == [second]
    assert client.delete(f"/api/cases/{first}").status_code == 404
    assert not any(p.name.startswith(".silinen") for p in (tmp_path / "cases").iterdir())


@pytest.mark.parametrize("case_id", ["..%2F..%2Fetc", "..", ".silinen-x", "A B", "yok-boyle"])
def test_delete_with_invalid_ids_touches_nothing(client, two_cases, tmp_path, case_id):
    assert client.delete(f"/api/cases/{case_id}").status_code in (404, 405)
    assert len(client.get("/api/cases").json()) == 2
    assert (tmp_path / "models" / "best_model.pt").is_file()


def test_delete_never_follows_a_symlink_out_of_the_cases_folder(client, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "case.json").write_text(json.dumps({"id": "evil", "name": "x", "status": "done",
                                                   "created_at": "2025-01-01T00:00:00"}))
    (tmp_path / "cases").mkdir(exist_ok=True)
    (tmp_path / "cases" / "evil").symlink_to(outside, target_is_directory=True)
    assert client.delete("/api/cases/evil").status_code == 404
    assert (outside / "case.json").is_file()


def test_delete_is_refused_while_the_analysis_runs(tiny_checkpoint, tmp_path, fake_brats_dir, monkeypatch):
    release = threading.Event()

    def slow(*args, **kwargs):
        release.wait(timeout=30)
        raise RuntimeError("test bitti")

    monkeypatch.setattr("backend.cases.predict_case", slow)
    client = _make_client(tiny_checkpoint, tmp_path, background=True)
    case_id = _upload(client, find_cases(fake_brats_dir)[0]["image"])["id"]

    response = client.delete(f"/api/cases/{case_id}")
    assert response.status_code == 409 and "Analiz sürerken" in response.json()["detail"]
    release.set()
    for _ in range(200):
        if client.get(f"/api/cases/{case_id}").json()["status"] == "failed":
            break
        time.sleep(0.05)
    for _ in range(40):   # the thread clears its busy mark just after writing the result
        if client.delete(f"/api/cases/{case_id}").status_code == 204:
            break
        time.sleep(0.05)
    assert client.get(f"/api/cases/{case_id}").status_code == 404


def test_frontend_has_compare_delete_and_shortcut_help(client):
    html = client.get("/").text
    for element_id in ("compare-button", "delete-button", "shortcut-help", "case-patient", "case-date", "warnings"):
        assert f'id="{element_id}"' in html
