"""Tests for the local web server: upload -> analysis -> review -> report."""

import io
import json
import shutil

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("monai")
nib = pytest.importorskip("nibabel")
from fastapi.testclient import TestClient  # noqa: E402

from backend.app import create_app  # noqa: E402
from src.brats.data import MODALITIES, find_cases  # noqa: E402


@pytest.fixture
def client(tiny_checkpoint, tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    shutil.copy(tiny_checkpoint, models / "best_model.pt")
    app = create_app(cases_dir=tmp_path / "cases", models_dir=models, background=False)
    return TestClient(app)


def _files(case):
    return {m: (f"{m}.nii.gz", open(path, "rb"), "application/gzip") for m, path in zip(MODALITIES, case["image"])}


@pytest.fixture
def uploaded(client, fake_brats_dir):
    response = client.post("/api/cases", data={"name": "Vaka A"}, files=_files(find_cases(fake_brats_dir)[0]))
    assert response.status_code == 201, response.text
    return response.json()["id"]


def test_upload_runs_analysis_and_returns_measurements(client, uploaded):
    case = client.get(f"/api/cases/{uploaded}").json()
    assert case["status"] == "done"
    assert case["name"] == "Vaka A"
    assert set(case["analysis"]["volumes_cm3"]) == {"TC", "WT", "ET"}
    assert isinstance(case["summary"], str) and case["summary"]
    assert case["model"]["is_demo"] is False


def test_segmentation_is_served_on_the_same_grid_as_the_scan(client, uploaded, tmp_path):
    shapes = {}
    for name in ("flair", "seg"):
        response = client.get(f"/api/cases/{uploaded}/volumes/{name}.nii.gz")
        assert response.status_code == 200
        path = tmp_path / f"{name}.nii.gz"
        path.write_bytes(response.content)
        shapes[name] = nib.load(path).shape
    assert shapes["seg"] == shapes["flair"]


def test_case_list_contains_the_uploaded_case(client, uploaded):
    listed = client.get("/api/cases").json()
    assert [c["id"] for c in listed] == [uploaded]
    assert listed[0]["status"] == "done"


def test_upload_rejects_scans_with_different_shapes(client, fake_brats_dir, tmp_path):
    files = _files(find_cases(fake_brats_dir)[0])
    odd = tmp_path / "odd.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((8, 8, 8), dtype=np.float32), np.eye(4)), odd)
    files["t2"] = ("t2.nii.gz", open(odd, "rb"), "application/gzip")
    response = client.post("/api/cases", files=files)
    assert response.status_code == 400
    assert "boyut" in response.json()["detail"]
    assert client.get("/api/cases").json() == []       # nothing half-created is left behind


def test_upload_rejects_a_file_that_is_not_nifti(client, fake_brats_dir):
    files = _files(find_cases(fake_brats_dir)[0])
    files["t1"] = ("t1.nii.gz", io.BytesIO(b"this is not an image"), "application/gzip")
    response = client.post("/api/cases", files=files)
    assert response.status_code == 400
    assert "T1" in response.json()["detail"]


def test_upload_requires_all_four_sequences(client, fake_brats_dir):
    files = _files(find_cases(fake_brats_dir)[0])
    del files["t1ce"]
    assert client.post("/api/cases", files=files).status_code == 422


def test_server_without_a_model_explains_instead_of_crashing(tmp_path, fake_brats_dir):
    empty = tmp_path / "models"
    empty.mkdir()
    client = TestClient(create_app(cases_dir=tmp_path / "cases", models_dir=empty, background=False))
    assert client.get("/api/model").json()["available"] is False
    response = client.post("/api/cases", files=_files(find_cases(fake_brats_dir)[0]))
    assert response.status_code == 503
    assert "model" in response.json()["detail"].lower()


def test_demo_model_is_flagged_and_real_model_wins_over_it(tiny_checkpoint, tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    shutil.copy(tiny_checkpoint, models / "demo_model.pt")
    client = TestClient(create_app(cases_dir=tmp_path / "cases", models_dir=models, background=False))
    assert client.get("/api/model").json()["is_demo"] is True
    shutil.copy(tiny_checkpoint, models / "best_model.pt")
    assert client.get("/api/model").json()["is_demo"] is False


def test_model_info_reports_test_dice_when_the_evaluation_file_is_present(client, tmp_path):
    assert client.get("/api/model").json()["test_dice"] is None
    summary = {"num_cases": 55, "dice": {r: {"mean": v} for r, v in (("TC", 0.81), ("WT", 0.9), ("ET", 0.76))}}
    (tmp_path / "models" / "test_summary.json").write_text(json.dumps(summary))
    info = client.get("/api/model").json()
    assert info["test_dice"] == {"TC": 0.81, "WT": 0.9, "ET": 0.76}
    assert info["test_cases"] == 55


def test_case_keeps_test_hd95_and_its_report_still_builds(client, fake_brats_dir, tmp_path):
    summary = {"num_cases": 3, "dice": {r: {"mean": 0.8} for r in ("TC", "WT", "ET")},
               "hd95": {"TC": {"mean": 6.5}, "WT": {"mean": 4.25}, "ET": {"mean": None}}}
    (tmp_path / "models" / "test_summary.json").write_text(json.dumps(summary))
    case_id = client.post("/api/cases", files=_files(find_cases(fake_brats_dir)[0])).json()["id"]
    case = client.get(f"/api/cases/{case_id}").json()
    assert case["model"]["test_hd95"] == {"TC": 6.5, "WT": 4.25, "ET": None}
    response = client.get(f"/api/cases/{case_id}/report.pdf")
    assert response.status_code == 200 and response.content.startswith(b"%PDF")


def test_frontend_shows_hd95_next_to_test_dice(client):
    script = client.get("/format.js").text
    assert "test_hd95" in script and "HD95 (mm)" in script


def test_failed_analysis_is_recorded_with_its_reason(client, fake_brats_dir, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("GPU bellegi yetmedi")

    monkeypatch.setattr("backend.cases.predict_case", boom)
    response = client.post("/api/cases", files=_files(find_cases(fake_brats_dir)[0]))
    case = client.get(f"/api/cases/{response.json()['id']}").json()
    assert case["status"] == "failed"
    assert "GPU bellegi yetmedi" in case["error"]
    assert client.get(f"/api/cases/{case['id']}/report.pdf").status_code == 409


def test_review_is_saved_with_the_case(client, uploaded):
    response = client.put(f"/api/cases/{uploaded}/review", json={"verdict": "partial", "note": "Arka sınır geniş"})
    assert response.status_code == 200
    review = client.get(f"/api/cases/{uploaded}").json()["review"]
    assert review["verdict"] == "partial" and review["note"] == "Arka sınır geniş"
    assert review["saved_at"]


def test_review_rejects_an_unknown_verdict(client, uploaded):
    assert client.put(f"/api/cases/{uploaded}/review", json={"verdict": "harika", "note": ""}).status_code == 422


def test_report_is_a_pdf(client, uploaded):
    client.put(f"/api/cases/{uploaded}/review", json={"verdict": "ok", "note": "Şüpheli bölge yok, ölçüm doğru"})
    response = client.get(f"/api/cases/{uploaded}/report.pdf")
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    assert response.content.startswith(b"%PDF") and len(response.content) > 5000


@pytest.mark.parametrize("case_id", ["yok-boyle-vaka", "..%2F..%2Fetc", "A B"])
def test_unknown_or_malformed_case_id_is_not_found(client, case_id):
    assert client.get(f"/api/cases/{case_id}").status_code == 404
    assert client.get(f"/api/cases/{case_id}/volumes/seg.nii.gz").status_code == 404


def test_only_known_volume_names_are_served(client, uploaded):
    assert client.get(f"/api/cases/{uploaded}/volumes/case.nii.gz").status_code == 404


def test_frontend_is_served_at_the_root(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "NeuraScan" in response.text
