"""The local server must survive bad files, a full disk, restarts and hostile web pages."""

import errno
import gzip
import io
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

import backend.cases as cases_module  # noqa: E402
import backend.scans as scans  # noqa: E402
from backend.app import create_app  # noqa: E402
from src.brats.data import MODALITIES, find_cases  # noqa: E402


@pytest.fixture
def app_factory(tiny_checkpoint, tmp_path):
    """Build the app again on the same folders: that is what a server restart is."""
    models = tmp_path / "models"
    models.mkdir()
    shutil.copy(tiny_checkpoint, models / "best_model.pt")
    return lambda background=False: create_app(cases_dir=tmp_path / "cases", models_dir=models, background=background)


@pytest.fixture
def client(app_factory):
    return TestClient(app_factory())


@pytest.fixture
def scan_paths(fake_brats_dir):
    return dict(zip(MODALITIES, find_cases(fake_brats_dir)[0]["image"]))


def _bytes(data, affine=None, header=None, suffix=".nii.gz"):
    image = nib.Nifti1Image(data, np.diag([-1.0, -1.0, 1.0, 1.0]) if affine is None else affine, header)
    raw = image.to_bytes()
    return gzip.compress(raw, 1) if suffix.endswith(".gz") else raw


def _post(client, scan_paths, replace=None, **form):
    files = {m: (f"{m}.nii.gz", open(p, "rb")) for m, p in scan_paths.items()}
    for modality, content in (replace or {}).items():
        files[modality] = ("x.nii.gz", io.BytesIO(content))
    return client.post("/api/cases", data=form, files=files)


def _case(client, scan_paths, **form):
    response = _post(client, scan_paths, **form)
    assert response.status_code == 201, response.text
    return response.json()


def _folder_names(tmp_path):
    # Folders only: the file .kilit is the lock of the running program (backend/folder_lock.py), not a leftover.
    return [p.name for p in (tmp_path / "cases").iterdir() if p.is_dir()]


# ---- 1. unusable content ------------------------------------------------------------
@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_voxels_are_rejected(client, scan_paths, tmp_path, bad):
    data = np.ones((32, 32, 32), np.float32)
    data[3, 3, 3] = bad
    assert _post(client, scan_paths, {"t2": _bytes(data)}).status_code == 400
    assert _folder_names(tmp_path) == []


def test_the_same_file_in_two_slots_is_rejected(client, scan_paths):
    twice = dict(scan_paths, t1ce=scan_paths["t1"])
    response = _post(client, twice)
    assert response.status_code == 400


# ---- 2. other web sites ---------------------------------------------------------------
def test_foreign_host_cannot_list_or_delete(client, scan_paths):
    case_id = _case(client, scan_paths)["id"]
    evil = {"Host": "evil.example"}                 # DNS rebinding: evil.example -> 127.0.0.1
    assert client.get("/api/cases", headers=evil).status_code == 400
    assert client.delete(f"/api/cases/{case_id}", headers=evil).status_code == 400
    assert client.get(f"/api/cases/{case_id}").status_code == 200


@pytest.mark.parametrize("headers", [
    {"Origin": "https://evil.example"},
    {"Origin": "null"},
    {"Origin": "http://testserver:9999"},           # same machine, another program's page
    {"Sec-Fetch-Site": "cross-site"},
])
def test_cross_origin_writes_are_refused(client, scan_paths, headers):
    case_id = _case(client, scan_paths)["id"]
    files = {m: (f"{m}.nii.gz", open(p, "rb")) for m, p in scan_paths.items()}
    assert client.post("/api/cases", files=files, headers=headers).status_code == 403
    assert client.delete(f"/api/cases/{case_id}", headers=headers).status_code == 403
    assert client.patch(f"/api/cases/{case_id}", json={"patient": "x"}, headers=headers).status_code == 403
    assert len(client.get("/api/cases").json()) == 1


def test_own_page_may_write(client, scan_paths):
    case_id = _case(client, scan_paths)["id"]
    own = {"Origin": "http://testserver", "Sec-Fetch-Site": "same-origin"}
    assert client.patch(f"/api/cases/{case_id}", json={"patient": "x"}, headers=own).status_code == 200


def test_security_headers_and_no_openapi(client):
    page = client.get("/")
    policy = page.headers["content-security-policy"]
    assert "default-src 'none'" in policy and "frame-ancestors 'none'" in policy
    assert "connect-src 'self'" in policy and "http" not in policy
    for path in ("/", "/app.js", "/api/cases", "/api/cases/yok-boyle"):
        assert client.get(path).headers["x-content-type-options"] == "nosniff"
        assert "frame-ancestors 'none'" in client.get(path).headers["content-security-policy"]
    assert client.get("/openapi.json").status_code == 404
    assert client.get("/api/cases").headers["cache-control"] == "no-store"


def test_script_types_do_not_depend_on_the_windows_registry(client):
    assert client.get("/app.js").headers["content-type"].startswith("text/javascript")
    assert client.get("/app.css").headers["content-type"].startswith("text/css")


# ---- 3. uncompressed files -------------------------------------------------------------
def test_uncompressed_nifti_is_accepted_without_a_memory_map(client, scan_paths, tmp_path):
    source = nib.load(scan_paths["t2"])
    raw = tmp_path / "t2.nii"
    raw.write_bytes(_bytes(np.asarray(source.dataobj), source.affine, suffix=".nii"))
    loaded = scans.read_scan(raw, "T2").data
    while loaded is not None:       # a memory map anywhere below would keep the file open (fatal on Windows)
        assert not isinstance(loaded, np.memmap)
        loaded = getattr(loaded, "base", None)
    assert [p.name for p in tmp_path.glob("t2.nii*")] == ["t2.nii"]

    response = _post(client, scan_paths, {"t2": raw.read_bytes()})
    assert response.status_code == 201
    case = client.get(f"/api/cases/{response.json()['id']}").json()
    assert case["status"] == "done", case["error"]


def test_misaligned_sequences_fail_with_a_clear_reason_but_rounding_does_not(client, scan_paths):
    source = nib.load(scan_paths["t2"])
    for shift, status in ((0.002, "done"), (4.0, "failed")):
        affine = source.affine.copy()
        affine[0, 3] += shift
        case = _case(client, scan_paths, replace={"t2": _bytes(np.asarray(source.dataobj), affine)})
        case = client.get(f"/api/cases/{case['id']}").json()
        assert case["status"] == status, case["error"]
    assert "hizalı değil" in case["error"]


# ---- 4. restart, retry, full disk -------------------------------------------------------
def _edit_json(tmp_path, case_id, **fields):
    path = tmp_path / "cases" / case_id / "case.json"
    path.write_text(json.dumps(json.loads(path.read_text(encoding="utf-8")) | fields), encoding="utf-8")


@pytest.mark.parametrize("status", ["queued", "running"])
def test_restart_marks_interrupted_cases_and_retry_finishes_them(app_factory, scan_paths, tmp_path, status):
    case_id = _case(TestClient(app_factory()), scan_paths)["id"]
    _edit_json(tmp_path, case_id, status=status, analysis=None, stability={"status": "running"})
    for name in (".yukleme-abc", ".silinen-def"):
        (tmp_path / "cases" / name).mkdir()
        (tmp_path / "cases" / name / "t1.nii.gz").write_bytes(b"x")

    client = TestClient(app_factory())
    case = client.get(f"/api/cases/{case_id}").json()
    assert case["status"] == "failed" and "yarıda kaldı" in case["error"]
    assert case["stability"]["status"] == "failed"
    assert _folder_names(tmp_path) == [case_id]

    response = client.post(f"/api/cases/{case_id}/analyze")
    assert response.status_code == 202
    case = client.get(f"/api/cases/{case_id}").json()
    assert case["status"] == "done" and case["error"] is None and case["analysis"]
    assert client.post(f"/api/cases/{case_id}/analyze").status_code == 409     # nothing to retry
    assert client.post("/api/cases/yok-boyle/analyze").status_code == 404


def _disk_full(*args, **kwargs):
    raise OSError(errno.ENOSPC, "No space left on device")


def test_full_disk_during_upload_is_507_and_leaves_nothing(client, scan_paths, tmp_path, monkeypatch):
    monkeypatch.setattr(scans.nib, "save", _disk_full)
    response = _post(client, scan_paths)
    assert response.status_code == 507 and "yer" in response.json()["detail"]
    assert _folder_names(tmp_path) == []


def test_full_disk_at_the_end_of_the_analysis_never_raises(client, scan_paths, monkeypatch):
    """Even when case.json itself cannot be written, the user sees a failed case, not "running" forever."""
    real = cases_module.CaseStore._write_json
    monkeypatch.setattr(cases_module.CaseStore, "_write_json",
                        lambda self, case: real(self, case) if case["status"] == "queued" else _disk_full())
    case_id = _case(client, scan_paths)["id"]
    case = client.get(f"/api/cases/{case_id}").json()
    assert case["status"] == "failed" and "yer kalmadı" in case["error"]
    assert client.get("/api/cases").json()[0]["status"] == "failed"
    monkeypatch.setattr(cases_module.CaseStore, "_write_json", real)
    client.post(f"/api/cases/{case_id}/analyze")
    assert client.get(f"/api/cases/{case_id}").json()["status"] == "done"


def test_a_half_written_mask_is_not_left_behind(client, scan_paths, tmp_path, monkeypatch):
    def half(checkpoint, images, out, progress=None):
        out.write_bytes(b"half")
        _disk_full()

    monkeypatch.setattr(cases_module, "predict_case", half)
    case = _case(client, scan_paths)
    assert client.get(f"/api/cases/{case['id']}").json()["status"] == "failed"
    assert sorted(p.name for p in (tmp_path / "cases" / case["id"]).iterdir()) == sorted(
        [f"{m}.nii.gz" for m in MODALITIES] + ["case.json"])


# ---- 5. corrupt case.json ----------------------------------------------------------------
@pytest.mark.parametrize("content", [b"", b"{\"id\": ", b"[1, 2]", b"{}", b"\xff\xfe\x00", b"null"])
def test_one_corrupt_case_does_not_break_the_list(client, scan_paths, tmp_path, content):
    good, bad = _case(client, scan_paths)["id"], _case(client, scan_paths)["id"]
    (tmp_path / "cases" / bad / "case.json").write_bytes(content)
    listed = {c["id"]: c for c in client.get("/api/cases").json()}
    assert listed[good]["status"] == "done" and listed[bad]["status"] == "failed"
    case = client.get(f"/api/cases/{bad}").json()
    assert "bozuk" in case["error"] and case["warnings"] == []
    # Editing must not overwrite what might still be repaired by hand.
    assert client.patch(f"/api/cases/{bad}", json={"patient": "x"}).status_code == 409
    assert client.post(f"/api/cases/{bad}/analyze").status_code == 409
    assert (tmp_path / "cases" / bad / "case.json").read_bytes() == content
    assert client.delete(f"/api/cases/{bad}").status_code == 204
    assert [c["id"] for c in client.get("/api/cases").json()] == [good]


# ---- 6. hostile or broken files --------------------------------------------------------------
def _header_only(shape, dtype=np.int16):
    header = nib.Nifti1Header()
    header.set_data_dtype(dtype)
    header.set_data_shape(shape)
    header["magic"] = b"n+1"
    header["vox_offset"] = 352
    header.set_sform(np.eye(4), code=1)
    return header.binaryblock + b"\0" * 4


@pytest.mark.parametrize("shape", [(513, 4, 4), (512, 512, 512)])
def test_too_large_grids_are_refused_from_the_header(client, scan_paths, shape):
    response = _post(client, scan_paths, {"flair": _header_only(shape)})
    assert response.status_code == 400 and "büyük" in response.json()["detail"]


def test_gzip_bomb_is_stopped(client, scan_paths):
    bomb = gzip.compress(_header_only((8, 8, 8)) + b"\0" * (80 * 1024 * 1024))
    assert len(bomb) < 200_000
    response = _post(client, scan_paths, {"flair": bomb})
    assert response.status_code == 400 and "FLAIR" in response.json()["detail"]


def test_file_over_the_size_limit_is_refused(client, scan_paths, monkeypatch):
    monkeypatch.setattr(scans, "MAX_FILE_BYTES", 1000)
    response = _post(client, scan_paths)
    assert response.status_code == 400 and "büyük" in response.json()["detail"]


def test_request_over_the_total_limit_is_refused_before_it_is_read(client):
    response = client.post("/api/cases", content=b"x", headers={
        "Content-Length": str(10 * 1024**3), "Content-Type": "multipart/form-data; boundary=a"})
    assert response.status_code == 413


@pytest.mark.parametrize("cut", [100, 400, 5000])
def test_truncated_files_are_refused(client, scan_paths, cut):
    raw = _bytes(np.arange(32**3, dtype=np.int16).reshape(32, 32, 32), suffix=".nii")
    for content in (raw[:cut], gzip.compress(raw[:cut]), gzip.compress(raw)[:cut]):
        response = _post(client, scan_paths, {"t1": content})
        assert response.status_code == 400 and "T1" in response.json()["detail"]


@pytest.mark.parametrize("affine", [np.diag([0.0, 1, 1, 1]), np.diag([np.nan, 1, 1, 1]), np.diag([1e6, 1, 1, 1])])
def test_unusable_affine_is_a_clear_400(client, scan_paths, affine):
    raw = bytearray(_bytes(np.ones((32, 32, 32), np.int16), np.eye(4), suffix=".nii"))
    header = nib.Nifti1Header(bytes(raw[:348]))
    header["srow_x"], header["srow_y"], header["srow_z"] = affine[:3]
    header["sform_code"], header["qform_code"] = 1, 0
    raw[:348] = header.binaryblock
    response = _post(client, scan_paths, {"t1": bytes(raw)})
    assert response.status_code == 400 and "konum" in response.json()["detail"]


def test_colour_and_complex_files_are_refused(client, scan_paths):
    for data in (np.ones((32, 32, 32), np.complex64),
                 np.zeros((32, 32, 32), np.dtype([("R", "u1"), ("G", "u1"), ("B", "u1")]))):
        assert _post(client, scan_paths, {"t1": _bytes(data)}).status_code == 400


def test_text_that_cannot_be_stored_is_a_400(client, scan_paths):
    case_id = _case(client, scan_paths)["id"]
    raw = {"content": b'{"patient": "\\ud800"}', "headers": {"Content-Type": "application/json"}}
    assert client.patch(f"/api/cases/{case_id}", **raw).status_code in (400, 422)
    raw["content"] = b'{"verdict": "ok", "note": "\\ud800"}'
    assert client.put(f"/api/cases/{case_id}/review", **raw).status_code in (400, 422)
    assert client.get(f"/api/cases/{case_id}").json()["review"] is None


def test_update_after_delete_is_404_and_does_not_bring_the_case_back(client, scan_paths, tmp_path):
    store = client.app.state.store
    case_id = _case(client, scan_paths)["id"]
    store.delete(case_id)
    with pytest.raises(cases_module.CaseNotFound):
        store.set_review(case_id, "ok", "")
    assert _folder_names(tmp_path) == []


def test_the_server_answers_while_an_upload_is_checked(app_factory, scan_paths, monkeypatch):
    """Validation runs in a worker thread, so the event loop stays free for the rest of the screen."""
    checking, release = threading.Event(), threading.Event()
    real = cases_module.read_scan

    def slow(*args, **kwargs):
        checking.set()
        release.wait(20)
        return real(*args, **kwargs)

    monkeypatch.setattr(cases_module, "read_scan", slow)
    with TestClient(app_factory()) as client:       # one shared event loop for all requests
        thread = threading.Thread(target=lambda: _post(client, scan_paths))
        thread.start()
        try:
            assert checking.wait(20)
            started = time.monotonic()
            assert client.get("/api/cases").status_code == 200
            assert time.monotonic() - started < 5
        finally:
            release.set()
            thread.join()


# ---- 8. identifying header text -------------------------------------------------------------
def test_identifying_header_text_is_not_stored(client, scan_paths, tmp_path):
    source = nib.load(scan_paths["t1"])
    image = nib.Nifti1Image(np.asarray(source.dataobj), source.affine)
    for field in ("descrip", "db_name", "aux_file", "intent_name"):
        image.header[field] = b"AYSE YILMAZ"
    image.header.extensions.append(nib.nifti1.Nifti1Extension("comment", b"TC 12345678901 AYSE YILMAZ"))
    case_id = _case(client, scan_paths, replace=None)["id"]
    response = _post(client, scan_paths, {"t1": gzip.compress(image.to_bytes())})
    case_id = response.json()["id"]
    stored = tmp_path / "cases" / case_id / "t1.nii.gz"
    raw = gzip.decompress(stored.read_bytes())
    assert b"AYSE" not in raw and b"12345678901" not in raw
    kept = nib.load(stored)
    assert np.array_equal(np.asarray(kept.dataobj), np.asarray(source.dataobj))
    assert np.allclose(kept.affine, source.affine) and len(kept.header.extensions) == 0
