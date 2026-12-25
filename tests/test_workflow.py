"""v2 workflow over the API: progress, provenance, correction, stability, timeline, export, sample patient, offline."""

import hashlib
import json
import shutil
import socket
import sys
import threading
import time
import types

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("monai")
nib = pytest.importorskip("nibabel")
from fastapi.testclient import TestClient  # noqa: E402

import backend.cases as cases_module  # noqa: E402
import backend.sample as sample_module  # noqa: E402
from backend.app import create_app  # noqa: E402
from backend.model_info import describe_model  # noqa: E402
from src.brats.data import MODALITIES, REGIONS, find_cases  # noqa: E402


@pytest.fixture
def models(tiny_checkpoint, tmp_path):
    folder = tmp_path / "models"
    folder.mkdir()
    shutil.copy(tiny_checkpoint, folder / "best_model.pt")
    return folder


@pytest.fixture
def client(models, tmp_path):
    return TestClient(create_app(cases_dir=tmp_path / "cases", models_dir=models, background=False))


def _upload(client, fake_brats_dir, index=0, **form):
    paths = find_cases(fake_brats_dir)[index]["image"]
    files = {m: (f"{m}.nii.gz", open(p, "rb")) for m, p in zip(MODALITIES, paths)}
    response = client.post("/api/cases", data=form, files=files)
    assert response.status_code == 201, response.text
    return client.get(f"/api/cases/{response.json()['id']}").json()


@pytest.fixture
def box_model(monkeypatch):
    """A "model" with a known answer: a 10x8x6 box of oedema (2) with a 4x4x4 enhancing cube (4) in it."""
    def predict(checkpoint, images, out, progress=None):
        for stage in ("prepare", "model"):
            progress(stage)
        reference = nib.load(images[0])
        labels = np.zeros(reference.shape, np.uint8)
        labels[4:14, 6:14, 10:16] = 2
        labels[6:10, 8:12, 11:15] = 4
        nib.save(nib.Nifti1Image(labels, reference.affine), out)

    monkeypatch.setattr(cases_module, "predict_case", predict)


def _volume(client, case_id, name, tmp_path):
    response = client.get(f"/api/cases/{case_id}/volumes/{name}.nii.gz")
    assert response.status_code == 200, name
    path = tmp_path / "download.nii.gz"
    path.write_bytes(response.content)
    image = nib.load(path, mmap=False)
    return np.asarray(image.dataobj), image.affine


def _put(client, case_id, labels, affine):
    return client.put(f"/api/cases/{case_id}/correction", content=nib.Nifti1Image(labels, affine).to_bytes(),
                      headers={"Content-Type": "application/octet-stream"})


# ---- progress and provenance -------------------------------------------------------------
def test_progress_is_visible_while_running_and_gone_afterwards(models, tmp_path, fake_brats_dir, monkeypatch):
    reached, release = threading.Event(), threading.Event()

    def slow(checkpoint, images, out, progress=None):
        progress("model")
        reached.set()
        release.wait(30)
        shape = nib.load(images[0])
        nib.save(nib.Nifti1Image(np.zeros(shape.shape, np.uint8), shape.affine), out)

    monkeypatch.setattr(cases_module, "predict_case", slow)
    client = TestClient(create_app(cases_dir=tmp_path / "cases", models_dir=models, background=True))
    case_id = _upload(client, fake_brats_dir)["id"]
    assert reached.wait(30)
    case = client.get(f"/api/cases/{case_id}").json()
    assert case["status"] == "running" and case["progress"] == {"stage": "model"}
    # An edit during the run neither disturbs the run nor freezes its progress into the file.
    assert client.patch(f"/api/cases/{case_id}", json={"patient": "P"}).json()["status"] == "running"
    assert client.post(f"/api/cases/{case_id}/analyze").status_code == 409
    release.set()
    for _ in range(200):
        case = client.get(f"/api/cases/{case_id}").json()
        if case["status"] == "done":
            break
        time.sleep(0.05)
    assert case["status"] == "done" and case["progress"] is None and case["patient"] == "P"


def test_provenance_names_weights_code_and_inputs(client, models, tmp_path, fake_brats_dir):
    case = _upload(client, fake_brats_dir)
    p = case["provenance"]
    weights = hashlib.sha256((models / "best_model.pt").read_bytes()).hexdigest()
    assert p["model_sha256"] == weights == case["model"]["sha256"] == client.get("/api/model").json()["sha256"]
    assert p["app_version"] and p["device"] and p["libraries"]["torch"] and "git_commit" in p
    assert p["settings"]["tta"] is False and p["settings"]["roi_size"] == [32, 32, 32]
    for modality in MODALITIES:
        stored = (tmp_path / "cases" / case["id"] / f"{modality}.nii.gz").read_bytes()
        assert p["input_sha256"][modality] == hashlib.sha256(stored).hexdigest()


def test_swapping_the_weights_during_the_analysis_is_noticed(client, models, fake_brats_dir, monkeypatch):
    real = cases_module.predict_case

    def swap(*args, **kwargs):
        real(*args, **kwargs)
        with open(models / "best_model.pt", "ab") as f:
            f.write(b"other weights")

    monkeypatch.setattr(cases_module, "predict_case", swap)
    case = _upload(client, fake_brats_dir)
    assert case["status"] == "failed" and "değişti" in case["error"] and case["analysis"] is None


# ---- test scores belong to exact weights ---------------------------------------------------
SUMMARY = {"num_cases": 5, "dice": {r: {"mean": 0.5} for r in REGIONS}}     # illustrative values


def _write_run(results, sha256):
    run = results / "run"
    run.mkdir(parents=True)
    (run / "model.json").write_text(json.dumps({"sha256": sha256}))
    (run / "test_summary.json").write_text(json.dumps(SUMMARY | {"num_cases": 7}))
    (run / "test_per_case.csv").write_text("case_id\n")


def test_published_scores_are_used_only_for_matching_weights(models, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "src.brats.test_stats",
                        types.SimpleNamespace(test_stats=lambda path: {"n": 7, "path": str(path)}))
    sha256 = describe_model(models, tmp_path / "none")["sha256"]
    _write_run(tmp_path / "match", sha256)
    info = describe_model(models, tmp_path / "match")
    assert info["test_cases"] == 7 and info["test_unverified"] is False and info["test_stats"]["n"] == 7

    _write_run(tmp_path / "other", "0" * 64)
    info = describe_model(models, tmp_path / "other")
    assert info["test_dice"] is None and info["test_stats"] is None


def test_external_result_needs_the_same_weights_and_a_finished_run(models, tmp_path):
    results = tmp_path / "results"
    sha256 = describe_model(models, tmp_path / "none")["sha256"]
    _write_run(results, sha256)
    assert describe_model(models, results)["external"] is None
    summary = {"checkpoint_sha256": sha256, "complete": True, "primary_group": "g", "groups": {"g": {
        "num_cases": 3, "dice_mean": {"mean": 0.5}, "dice": {r: {"mean": 0.5} for r in REGIONS}}}}
    path = results / "run" / "external_x" / "external_summary.json"
    path.parent.mkdir()
    path.write_text(json.dumps(summary))
    assert describe_model(models, results)["external"] == {"cases": 3, "dice_mean": 0.5, "dice": dict.fromkeys(REGIONS, 0.5)}
    for change in ({"complete": False}, {"checkpoint_sha256": "0" * 64}):
        path.write_text(json.dumps(summary | change))
        assert describe_model(models, results)["external"] is None


def test_summary_beside_the_weights_must_name_them_or_is_flagged(models, tmp_path):
    summary, results = models / "test_summary.json", tmp_path / "none"
    sha256 = describe_model(models, results)["sha256"]
    summary.write_text(json.dumps(SUMMARY))
    info = describe_model(models, results)
    assert info["test_dice"]["WT"] == 0.5 and info["test_unverified"] is True
    summary.write_text(json.dumps(SUMMARY | {"checkpoint_sha256": sha256}))
    assert describe_model(models, results)["test_unverified"] is False
    summary.write_text(json.dumps(SUMMARY | {"checkpoint_sha256": "0" * 64}))
    assert describe_model(models, results)["test_dice"] is None


# ---- correction ------------------------------------------------------------------------------------
def test_correction_is_measured_and_the_model_mask_stays(client, box_model, fake_brats_dir, tmp_path):
    case = _upload(client, fake_brats_dir)
    assert case["analysis"]["volumes_cm3"]["WT"] == pytest.approx(0.48)
    seg_file = tmp_path / "cases" / case["id"] / "seg.nii.gz"
    before = seg_file.read_bytes()
    labels, affine = _volume(client, case["id"], "seg", tmp_path)
    labels = labels.copy()
    labels[4:14, 6:14, 10:16][labels[4:14, 6:14, 10:16] == 2] = 0           # only the 64 mm³ cube is left

    response = _put(client, case["id"], labels, affine)
    assert response.status_code == 200, response.text
    correction = response.json()["correction"]
    assert correction["revision"] == 1 and correction["saved_at"]
    assert correction["analysis"]["volumes_cm3"] == pytest.approx({"WT": 0.064, "TC": 0.064, "ET": 0.064})
    assert correction["dice_vs_model"] == pytest.approx({"WT": 2 * 64 / (64 + 480), "TC": 1.0, "ET": 1.0})
    assert correction["changed_cm3"] == pytest.approx(0.416)
    assert "0,1 cm³" in correction["summary"]
    assert response.json()["analysis"] == case["analysis"] and seg_file.read_bytes() == before
    stored, stored_affine = _volume(client, case["id"], "seg_corrected", tmp_path)
    assert np.array_equal(stored, labels) and np.allclose(stored_affine, affine)

    assert _put(client, case["id"], labels, affine).json()["correction"]["revision"] == 2
    assert client.get(f"/api/cases/{case['id']}/report.pdf").status_code == 200
    undone = client.delete(f"/api/cases/{case['id']}/correction").json()
    assert undone["correction"] is None
    assert client.get(f"/api/cases/{case['id']}/volumes/seg_corrected.nii.gz").status_code == 404
    assert _put(client, case["id"], labels, affine).json()["correction"]["revision"] == 3   # numbers are not reused


@pytest.mark.parametrize("codes", ["RAS", "PSR", "LAI"])
def test_a_drawing_in_another_orientation_is_turned_back(client, box_model, fake_brats_dir, tmp_path, codes):
    case_id = _upload(client, fake_brats_dir)["id"]
    labels, affine = _volume(client, case_id, "seg", tmp_path)
    image = nib.Nifti1Image(labels, affine)
    turn = nib.orientations.ornt_transform(nib.io_orientation(affine), nib.orientations.axcodes2ornt(codes))
    turned = image.as_reoriented(turn)
    correction = _put(client, case_id, np.asarray(turned.dataobj), turned.affine).json()["correction"]
    assert correction["changed_cm3"] == 0.0 and correction["dice_vs_model"] == {r: 1.0 for r in REGIONS}
    stored, _ = _volume(client, case_id, "seg_corrected", tmp_path)
    assert np.array_equal(stored, labels)


def test_unusable_corrections_are_refused_and_change_nothing(client, box_model, fake_brats_dir, tmp_path):
    case_id = _upload(client, fake_brats_dir)["id"]
    labels, affine = _volume(client, case_id, "seg", tmp_path)
    shifted = affine.copy()
    shifted[0, 3] += 1.0
    three = labels.copy()
    three[0, 0, 0] = 3
    half = labels.astype(np.float32)
    half[0, 0, 0] = 0.5
    for bad_labels, bad_affine in ((labels[:-1], affine), (labels, shifted), (three, affine), (half, affine)):
        response = _put(client, case_id, bad_labels, bad_affine)
        assert response.status_code == 400 and response.json()["detail"]
    assert client.put(f"/api/cases/{case_id}/correction", content=b"not a nifti").status_code == 400
    assert client.put(f"/api/cases/{case_id}/correction", content=b"").status_code == 400
    assert client.get(f"/api/cases/{case_id}").json()["correction"] is None
    assert client.put("/api/cases/yok-boyle/correction", content=b"x").status_code == 404


def test_failed_save_keeps_the_previous_correction(client, box_model, fake_brats_dir, tmp_path, monkeypatch):
    case_id = _upload(client, fake_brats_dir)["id"]
    labels, affine = _volume(client, case_id, "seg", tmp_path)
    first = _put(client, case_id, labels, affine).json()["correction"]

    def full(self, case):
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(cases_module.CaseStore, "_write_json", full)
        assert _put(client, case_id, np.zeros_like(labels), affine).status_code == 507
    assert client.get(f"/api/cases/{case_id}").json()["correction"] == first
    stored, _ = _volume(client, case_id, "seg_corrected", tmp_path)
    assert np.array_equal(stored, labels)
    assert not list((tmp_path / "cases" / case_id).glob(".yeni*"))


def test_an_emptied_correction_is_not_described_as_the_models_opinion(client, box_model, fake_brats_dir, tmp_path):
    case_id = _upload(client, fake_brats_dir)["id"]
    labels, affine = _volume(client, case_id, "seg", tmp_path)
    summary = _put(client, case_id, np.zeros_like(labels), affine).json()["correction"]["summary"]
    assert summary.startswith("Elle düzeltmede") and "Model" not in summary


# ---- reviews ------------------------------------------------------------------------------------------
def test_reviews_are_append_only(client, box_model, fake_brats_dir):
    case_id = _upload(client, fake_brats_dir)["id"]
    for verdict in ("wrong", "partial", "ok"):
        case = client.put(f"/api/cases/{case_id}/review", json={"verdict": verdict, "note": verdict}).json()
    assert case["review"]["verdict"] == "ok"
    assert [r["verdict"] for r in case["reviews"]] == ["wrong", "partial"]


# ---- stability ----------------------------------------------------------------------------------------------
def _fake_stability(monkeypatch, function):
    monkeypatch.setitem(sys.modules, "src.brats.stability", types.SimpleNamespace(stability_map=function))


def test_stability_map_is_stored_with_its_numbers(client, box_model, fake_brats_dir, tmp_path, monkeypatch):
    numbers = {"views": 4, "volumes_cm3": {r: {"min": 1.0, "max": 2.0} for r in REGIONS}, "disagree_cm3": 0.5}

    def stability_map(checkpoint, image_paths, out_path, progress=None):
        image = nib.load(image_paths[0])
        nib.save(nib.Nifti1Image(np.ones(image.shape, np.uint8), image.affine), out_path)
        return numbers

    _fake_stability(monkeypatch, stability_map)
    case_id = _upload(client, fake_brats_dir)["id"]
    assert client.get(f"/api/cases/{case_id}/volumes/stability.nii.gz").status_code == 404
    response = client.post(f"/api/cases/{case_id}/stability")
    assert response.status_code == 202
    assert response.json()["stability"] == {"status": "done", "error": None, **numbers}
    assert _volume(client, case_id, "stability", tmp_path)[0].max() == 1
    assert client.post(f"/api/cases/{case_id}/stability").status_code == 202     # done: nothing is computed again


def test_failed_stability_leaves_the_result_alone_and_can_be_retried(client, box_model, fake_brats_dir, monkeypatch):
    def broken(*args, **kwargs):
        raise MemoryError

    _fake_stability(monkeypatch, broken)
    case_id = _upload(client, fake_brats_dir)["id"]
    case = client.post(f"/api/cases/{case_id}/stability").json()
    assert case["status"] == "done" and case["stability"]["status"] == "failed"
    assert "belleği yetmedi" in case["stability"]["error"].lower()
    assert client.post(f"/api/cases/{case_id}/stability").json()["stability"]["status"] == "failed"


def test_stability_needs_the_same_weights(client, box_model, models, fake_brats_dir):
    case_id = _upload(client, fake_brats_dir)["id"]
    with open(models / "best_model.pt", "ab") as f:
        f.write(b"x")
    response = client.post(f"/api/cases/{case_id}/stability")
    assert response.status_code == 409 and "model" in response.json()["detail"]


# ---- timeline and export ----------------------------------------------------------------------------------
def test_timeline_orders_studies_and_uses_the_correction(client, box_model, fake_brats_dir, tmp_path):
    late = _upload(client, fake_brats_dir, 0, name="Geç", patient="Hasta 7", study_date="2026-03-01")["id"]
    early = _upload(client, fake_brats_dir, 1, name="Erken", patient="Hasta 7", study_date="2026-01-01")["id"]
    undated = _upload(client, fake_brats_dir, 2, name="Tarihsiz", patient="Hasta 7")["id"]
    _upload(client, fake_brats_dir, 3, patient="Başkası", study_date="2026-02-01")
    labels, affine = _volume(client, late, "seg", tmp_path)
    _put(client, late, np.zeros_like(labels), affine)

    result = client.get("/api/timeline", params={"patient": "Hasta 7"}).json()
    assert result["patient"] == "Hasta 7"
    assert [s["id"] for s in result["studies"]] == [early, late]
    assert [s["source"] for s in result["studies"]] == ["model", "corrected"]
    assert result["studies"][0]["volumes_cm3"]["WT"] == pytest.approx(0.48)
    assert result["studies"][1]["volumes_cm3"]["WT"] == 0.0
    assert set(result["studies"][0]) == {"id", "name", "study_date", "volumes_cm3", "source", "model_sha256",
                                         "warnings", "sample"}
    assert result["undated"] == [{"id": undated, "name": "Tarihsiz"}]
    assert client.get("/api/timeline", params={"patient": " "}).json()["studies"] == []


def test_export_has_measurements_provenance_and_review(client, box_model, fake_brats_dir):
    case = _upload(client, fake_brats_dir, patient="P")
    client.put(f"/api/cases/{case['id']}/review", json={"verdict": "ok", "note": "iyi"})
    response = client.get(f"/api/cases/{case['id']}/export.json")
    assert response.status_code == 200 and "attachment" in response.headers["content-disposition"]
    content = response.json()
    assert content["measurements"] == case["analysis"] and content["measurement_source"] == "model"
    assert content["provenance"] == case["provenance"] and content["review"]["note"] == "iyi"


# ---- the sample patient --------------------------------------------------------------------------------------
@pytest.fixture
def no_model_client(tmp_path):
    (tmp_path / "empty").mkdir()
    return TestClient(create_app(cases_dir=tmp_path / "cases", models_dir=tmp_path / "empty", background=False))


def test_sample_opens_without_a_model_and_only_once(no_model_client):
    client = no_model_client
    started = time.monotonic()
    response = client.post("/api/cases/sample")
    seconds = time.monotonic() - started
    assert response.status_code == 201, response.text
    assert seconds < 30         # a few seconds on a laptop; the margin is for slow CI machines
    follow_up = response.json()
    assert client.post("/api/cases/sample").json() == follow_up
    listed = client.get("/api/cases").json()
    assert len(listed) == 2 and all(c["sample"] is True and c["status"] == "done" for c in listed)
    assert listed[0]["id"] == follow_up["id"]

    first = client.get(f"/api/cases/{listed[1]['id']}").json()
    for case in (first, follow_up):
        assert "ÖRNEK" in case["name"] and "ÖRNEK" in case["patient"]
        assert "CC BY-SA 4.0" in case["sample_note"] and "doğruluğunu değil" in case["sample_note"]
        assert case["provenance"]["model_sha256"] == case["model"]["sha256"]
        assert client.get(f"/api/cases/{case['id']}/report.pdf").status_code == 200
    assert "yapay takip çekimi" in follow_up["name"]
    assert "Yapay takip çekimi: bilgisayarla üretildi" in follow_up["sample_note"]
    for region in REGIONS:
        assert 0 < follow_up["analysis"]["volumes_cm3"][region] < first["analysis"]["volumes_cm3"][region]

    studies = client.get("/api/timeline", params={"patient": first["patient"]}).json()["studies"]
    assert [s["id"] for s in studies] == [first["id"], follow_up["id"]]
    # Deleting one and asking again brings back only the missing one; edits on the other survive.
    client.put(f"/api/cases/{follow_up['id']}/review", json={"verdict": "ok", "note": "benim notum"})
    client.delete(f"/api/cases/{first['id']}")
    assert client.post("/api/cases/sample").json()["review"]["note"] == "benim notum"
    assert len(client.get("/api/cases").json()) == 2


def test_sample_files_are_small_lps_and_free_of_header_text():
    assets = sample_module.ASSETS
    assert sum(p.stat().st_size for p in assets.iterdir()) <= 10_000_000
    for modality in MODALITIES:
        image = nib.load(assets / f"{modality}.nii.gz")
        assert nib.aff2axcodes(image.affine) == ("L", "P", "S") and image.shape == (240, 240, 155)
        assert image.get_data_dtype() == np.int16
        assert not image.header["descrip"].item() and not image.header.extensions
    readme = (assets / "README.md").read_text(encoding="utf-8")
    assert "CC BY-SA 4.0" in readme and "medicaldecathlon.com" in readme


def test_the_generated_follow_up_is_the_one_that_was_analysed():
    info = json.loads((sample_module.ASSETS / "sample.json").read_text(encoding="utf-8"))
    scans, _ = sample_module.follow_up_scans()
    for modality, data in scans.items():
        # Relative, because another processor may round a few voxels the other way.
        assert int(data.sum(dtype=np.int64)) == pytest.approx(info["follow_up_sums"][modality], rel=1e-6)


# ---- offline ----------------------------------------------------------------------------------------------------
def test_a_full_workflow_never_leaves_this_computer(models, tmp_path, fake_brats_dir, monkeypatch):
    """Real server on a real port; every connection and name lookup in the process is recorded."""
    httpx = pytest.importorskip("httpx")
    uvicorn = pytest.importorskip("uvicorn")
    contacted = []

    def local(address):
        host = address[0] if isinstance(address, tuple) else address
        contacted.append(host)
        if isinstance(address, tuple) and host not in ("127.0.0.1", "::1", "localhost", None, ""):
            raise AssertionError(f"tried to reach {address}")

    def guarded(name):
        real = getattr(socket.socket, name)

        def call(self, address, *args):
            local(address)
            return real(self, address, *args)
        return call

    monkeypatch.setattr(socket.socket, "connect", guarded("connect"))
    monkeypatch.setattr(socket.socket, "connect_ex", guarded("connect_ex"))
    real_lookup = socket.getaddrinfo

    def lookup(host, *args, **kwargs):
        local((host.decode() if isinstance(host, bytes) else host, 0))
        return real_lookup(host, *args, **kwargs)
    monkeypatch.setattr(socket, "getaddrinfo", lookup)
    with pytest.raises(AssertionError):         # the guard itself works
        socket.create_connection(("192.0.2.1", 80), timeout=1)
    contacted.clear()

    def stability_map(checkpoint, image_paths, out_path, progress=None):
        shutil.copy(image_paths[0], out_path)
        return {"views": 4, "volumes_cm3": {}, "disagree_cm3": 0.0}

    try:
        import src.brats.stability  # noqa: F401 - the real one, once it exists
    except ImportError:
        _fake_stability(monkeypatch, stability_map)

    app = create_app(cases_dir=tmp_path / "cases", models_dir=models)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.02)
    port = server.servers[0].sockets[0].getsockname()[1]
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=120) as web:
            def wait(case_id, finished):
                for _ in range(600):
                    case = web.get(f"/api/cases/{case_id}").json()
                    if finished(case):
                        return case
                    time.sleep(0.1)
                raise AssertionError(case)

            assert web.get("/").status_code == 200 and web.get("/api/model").json()["available"]
            files = {m: (f"{m}.nii.gz", open(p, "rb")) for m, p in
                     zip(MODALITIES, find_cases(fake_brats_dir)[0]["image"])}
            case_id = web.post("/api/cases", files=files).json()["id"]
            assert wait(case_id, lambda c: c["status"] in ("done", "failed"))["status"] == "done"
            mask = web.get(f"/api/cases/{case_id}/volumes/seg.nii.gz").content
            assert web.put(f"/api/cases/{case_id}/correction", content=mask).status_code == 200
            assert web.post(f"/api/cases/{case_id}/stability").status_code == 202
            assert wait(case_id, lambda c: c["stability"]["status"] != "running")["stability"]["status"] == "done"
            assert web.put(f"/api/cases/{case_id}/review", json={"verdict": "ok", "note": ""}).status_code == 200
            assert web.get(f"/api/cases/{case_id}/report.pdf").status_code == 200
            assert web.get(f"/api/cases/{case_id}/export.json").status_code == 200
            assert web.post("/api/cases/sample").status_code == 201
            assert web.get("/api/compare", params={"a": "ornek-1", "b": "ornek-2"}).status_code == 200
            assert web.delete(f"/api/cases/{case_id}").status_code == 204
    finally:
        server.should_exit = True
        thread.join(20)
    assert contacted and set(contacted) <= {"127.0.0.1", "::1", "localhost"}
