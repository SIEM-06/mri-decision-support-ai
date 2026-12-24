"""Raw hospital files over the API: import, matching, preparation, and that nothing personal stays behind."""

import errno
import gzip
import io
import json
import logging
import shutil
import tempfile
import threading
import time
from datetime import datetime, timedelta

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("monai")
nib = pytest.importorskip("nibabel")
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402
from pydicom.uid import generate_uid  # noqa: E402
from scipy import ndimage  # noqa: E402

import backend.app as app_module  # noqa: E402
import backend.cases as cases_module  # noqa: E402
import backend.imports as imports_module  # noqa: E402
import backend.uploads as uploads_module  # noqa: E402
from backend.app import create_app  # noqa: E402
from backend.imports import role_from_name  # noqa: E402
from src.brats.data import MODALITIES, find_cases  # noqa: E402
from tests import raw_study  # noqa: E402
from tests.raw_study import BIRTH, HOSPITAL, NAME, NOTE  # noqa: E402
from tests.test_prep_dicom import write_slice  # noqa: E402


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    """(ZIP of the study, folder with its files, UIDs)."""
    root = tmp_path_factory.mktemp("study")
    uids = raw_study.write_study(root / "files")
    return raw_study.zipped(root / "files", root / "study.zip"), root / "files", uids


@pytest.fixture
def app_factory(tiny_checkpoint, tmp_path, monkeypatch):
    models = tmp_path / "models"
    models.mkdir()
    shutil.copy(tiny_checkpoint, models / "best_model.pt")
    raw_study.use_true_brain(monkeypatch)
    raw_study.use_known_model(monkeypatch, cases_module)
    return lambda background=False: create_app(cases_dir=tmp_path / "cases", models_dir=models, background=background)


@pytest.fixture
def client(app_factory):
    return TestClient(app_factory())


def send(client, *files):
    return client.post("/api/imports", files=[("files", (name, content)) for name, content in files])


def send_zip(client, study):
    response = send(client, (f"{NAME}.zip", study[0].read_bytes()))
    assert response.status_code == 201, response.text
    return response.json()


def roles_of(opened, study=0):
    return {role: g and g["key"] for role, g in opened["studies"][study]["guess"].items()}


def make_case(client, opened, **body):
    body = {"study": opened["studies"][0]["key"], "roles": roles_of(opened), "name": "V", "patient": "P1",
            "study_date": "2026-01-05"} | body
    return client.post(f"/api/imports/{opened['id']}/case", json=body)


def raw_folders(tmp_path):
    return [p.name for p in (tmp_path / "cases").glob(".*") if p.is_dir()]


def every_byte(root):
    """(path, content) of every file, also unpacked where it is compressed."""
    for path in root.rglob("*"):
        if path.is_file():
            content = path.read_bytes()
            yield path, content
            if content[:2] == b"\x1f\x8b":
                yield path, gzip.decompress(content)


def assert_nothing_personal(root, uids):
    words = [NAME, NAME.lower(), HOSPITAL, NOTE, BIRTH, *uids]
    needles = [word.encode(code) for word in words for code in ("utf-8", "utf-16-le", "utf-16-be")]
    seen = 0
    for path, content in every_byte(root):
        seen += 1
        for needle in needles:
            assert needle not in content, (path, needle)
            assert needle.decode("latin-1") not in str(path)
    return seen


# ---- the way through -----------------------------------------------------------------------------
def test_study_is_described_matched_and_analysed(client, study, tmp_path):
    opened = send_zip(client, study)
    (visit,) = opened["studies"]
    assert set(opened) == {"id", "expires_at", "studies"} and visit["study_date"] == "2026-01-05"
    by_key = {s["key"]: s for s in visit["series"]}
    assert len(by_key) == 4
    for role in MODALITIES:
        picked = by_key[visit["guess"][role]["key"]]
        assert picked["label"] == f"{role} {NAME}" and visit["guess"][role]["reason"]
        assert picked["num_slices"] == 96 and picked["voxel_mm"] == [2, 2, 2] and picked["plane"] == "axial"
        assert picked["contrast_agent"] is (role == "t1ce") and picked["problem"] is None and picked["warnings"] == []

    image = client.get(f"/api/imports/{opened['id']}/preview/{visit['guess']['t1ce']['key']}.png")
    assert image.headers["content-type"] == "image/png"
    assert np.asarray(Image.open(io.BytesIO(image.content))).std() > 10
    assert client.get(f"/api/imports/{opened['id']}/preview/../../x.png").status_code == 404

    response = make_case(client, opened)
    assert response.status_code == 201, response.text
    case = client.get(f"/api/cases/{response.json()['id']}").json()
    assert case["status"] == "done", case["error"]
    assert case["patient"] == "P1" and case["study_date"] == "2026-01-05" and case["progress"] is None
    # 24 x 20 x 16 voxels of 1 mm.
    assert case["analysis"]["volumes_cm3"]["WT"] == pytest.approx(7.68)

    p = case["preparation"]
    assert set(p) == {"source", "reference_role", "steps", "warnings", "roles", "native_grid", "transforms", "missing"}
    assert p["source"] == "dicom" and p["reference_role"] == "t1ce" and p["missing"] == []
    assert p["native_grid"]["shape"] == [96, 96, 96]
    assert p["roles"]["t1ce"] == {"registration_quality": None, "voxel_mm": [2, 2, 2], "num_slices": 96}
    assert all(p["roles"][r]["registration_quality"] > 0.25 for r in ("flair", "t1", "t2"))
    assert "shape" not in [w["code"] for w in case["warnings"]]          # our own grid is no reason for a warning

    settings = case["provenance"]["preparation"]
    assert settings["settings"]["reference_role"] == "t1ce" and settings["settings"]["spacing_mm"] == 1.0
    assert len(settings["skullstrip_sha256"]) == 64 and settings["libraries"]["SimpleITK"] and settings["libraries"]["pydicom"]
    used = case["provenance"]["settings"]
    assert used["modalities"] == list(MODALITIES) and used["et_min_voxels"] == 0 and used["inference"]["blend"]

    folder = tmp_path / "cases" / case["id"]
    assert sorted(f.name for f in folder.iterdir()) == sorted(
        ["case.json", "seg.nii.gz", *(f"{m}.nii.gz" for m in MODALITIES)])
    assert raw_folders(tmp_path) == []
    assert client.get(f"/api/imports/{opened['id']}/preview/s001.png").status_code == 404


def test_no_identity_and_no_face_are_stored_or_logged(client, study, tmp_path, caplog, capfd, monkeypatch):
    """Every stored byte, unpacked, is searched for what the DICOM files say about the patient."""
    caplog.set_level(logging.DEBUG)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "system-temp"))
    (tmp_path / "system-temp").mkdir()
    opened = send_zip(client, study)
    # The search must be able to find something: while the import is open, the raw files are there.
    with pytest.raises(AssertionError):
        assert_nothing_personal(tmp_path / "cases", study[2])
    case_id = make_case(client, opened).json()["id"]
    for path in ("export.json", "export.fhir.json", "report.pdf"):
        assert client.get(f"/api/cases/{case_id}/{path}").status_code == 200
    assert assert_nothing_personal(tmp_path / "cases", study[2]) >= 6
    assert list((tmp_path / "system-temp").iterdir()) == []

    said = caplog.text + "".join(capfd.readouterr()) + client.get(f"/api/cases/{case_id}").text \
        + client.get(f"/api/cases/{case_id}/export.fhir.json").text
    for word in (NAME, HOSPITAL, NOTE, BIRTH, *study[2]):
        assert word not in said

    # The skull (a bright shell around the brain) is in no stored image.
    affine, brain = raw_study.heads()[1], raw_study.world(1)[2]
    for modality in MODALITIES:
        image = nib.load(tmp_path / "cases" / case_id / f"{modality}.nii.gz")
        index = np.argwhere(np.asarray(image.dataobj) != 0)
        old = np.rint(nib.affines.apply_affine(np.linalg.inv(affine) @ image.affine, index)).astype(int)
        assert ndimage.binary_dilation(brain)[tuple(old.T)].all()


def test_loose_files_more_than_a_thousand(client, study):
    """Starlette stops at 1000 files; a hospital study does not."""
    files = [(f"{NAME}/{p.name}", p.read_bytes()) for p in sorted(study[1].iterdir())]
    files += [(f"nota{n}.txt", b"not an image") for n in range(700)]
    assert len(files) > 1000
    response = send(client, *files)
    assert response.status_code == 201 and len(response.json()["studies"][0]["series"]) == 4


def test_two_dates_are_two_studies(client, tmp_path):
    raw_study.write_study(tmp_path / "a", date="20260105", sequences=("t1ce",))
    raw_study.write_study(tmp_path / "b", date="20260401", sequences=("t1ce", "t2"))
    files = [(p.name, p.read_bytes()) for folder in ("a", "b") for p in sorted((tmp_path / folder).iterdir())]
    opened = send(client, *files).json()
    assert [(s["study_date"], len(s["series"])) for s in opened["studies"]] == [("2026-01-05", 1), ("2026-04-01", 2)]
    # A series of the other date cannot be picked.
    other = opened["studies"][1]["series"][0]["key"]
    roles = dict.fromkeys(MODALITIES) | {m: other for m in MODALITIES}
    assert make_case(client, opened, roles=roles).status_code == 400


# ---- NIfTI ----------------------------------------------------------------------------------------
def test_ready_files_go_through_unchanged(client, tmp_path, monkeypatch):
    """The BraTS layout: same voxels in the case, no preparation, as with the old four-file form."""
    grid = np.stack(np.meshgrid(*[np.linspace(-1, 1, 130)] * 3, indexing="ij"))
    brain = (grid**2).sum(axis=0) < 0.9
    rng = np.random.default_rng(0)
    affine = np.diag([-1.0, -1.0, 1.0, 1.0])
    given, files = {}, []
    for modality in MODALITIES:
        given[modality] = np.where(brain, rng.integers(1, 900, brain.shape), 0).astype(np.int16)
        header = nib.Nifti1Header()
        header["descrip"] = NAME.encode()
        image = nib.Nifti1Image(given[modality], affine, header)
        files.append((f"{NAME}_{modality}.nii.gz", gzip.compress(image.to_bytes(), 1)))
    opened = send(client, *files).json()
    (visit,) = opened["studies"]
    assert visit["study_date"] is None and all(visit["guess"].values())
    assert visit["series"][0]["kind"] == "NIfTI" and visit["series"][0]["label"].startswith(NAME)
    assert client.get(f"/api/imports/{opened['id']}/preview/{visit['series'][0]['key']}.png").status_code == 200
    case = client.get(f"/api/cases/{make_case(client, opened).json()['id']}").json()
    assert case["status"] == "done" and case["preparation"] is None and "preparation" not in case["provenance"]
    assert "shape" in [w["code"] for w in case["warnings"]]             # not our grid: the old warning stays
    for modality in MODALITIES:
        stored = nib.load(tmp_path / "cases" / case["id"] / f"{modality}.nii.gz")
        np.testing.assert_array_equal(np.asarray(stored.dataobj), given[modality])
        np.testing.assert_array_equal(stored.affine, affine)
    assert_nothing_personal(tmp_path / "cases", [])


@pytest.mark.parametrize("name, role", [
    ("BraTS20_001_flair.nii.gz", "flair"), ("x_t1.nii", "t1"), ("x_t1ce.nii.gz", "t1ce"), ("T1_post.nii.gz", "t1ce"),
    ("sub-1_T1w.nii.gz", "t1"), ("a-t2w.nii", "t2"), ("BraTS-GLI-1-t1n.nii.gz", "t1"), ("BraTS-GLI-1-t2f.nii.gz", "flair"),
    ("x_seg.nii.gz", None), ("t1_t2.nii.gz", None), ("kontrastli_t1.nii.gz", "t1ce"), ("beyin.nii.gz", None),
])
def test_role_from_file_name(name, role):
    assert role_from_name(name) == role


def test_broken_nifti_is_listed_with_its_problem(client):
    good = nib.Nifti1Image(np.ones((20, 20, 20), np.int16), np.eye(4)).to_bytes()
    flat = nib.Nifti1Image(np.ones((20, 20, 3), np.int16), np.eye(4)).to_bytes()
    opened = send(client, ("a_t1.nii", good), ("b_t2.nii", flat), ("c_flair.nii.gz", b"\x1f\x8bnonsense")).json()
    (visit,) = opened["studies"]
    problems = {s["label"]: s["problem"] for s in visit["series"]}
    assert problems["a_t1.nii"] is None and problems["b_t2.nii"] and problems["c_flair.nii.gz"]
    assert visit["guess"]["t2"] is None and visit["guess"]["flair"] is None
    bad = next(s["key"] for s in visit["series"] if s["problem"])
    assert client.get(f"/api/imports/{opened['id']}/preview/{bad}.png").status_code == 404


# ---- what the user can get wrong ---------------------------------------------------------------------
def test_missing_sequence_needs_a_model_that_supports_it(client, study, tmp_path, monkeypatch):
    opened = send_zip(client, study)
    roles = roles_of(opened) | {"flair": None}
    assert client.get("/api/model").json()["supports_missing"] is False
    response = make_case(client, opened, roles=roles)
    assert response.status_code == 400 and "FLAIR" in response.json()["detail"]
    assert client.get("/api/cases").json() == []

    # The import is still open, so the same files can be tried again, here with a model trained for it.
    real = app_module.describe_model
    monkeypatch.setattr(app_module, "describe_model", lambda *a: real(*a) | {"supports_missing": True})
    response = make_case(client, opened, roles=roles)
    case = client.get(f"/api/cases/{response.json()['id']}").json()
    assert case["status"] == "done" and case["preparation"]["missing"] == ["flair"]
    assert not (tmp_path / "cases" / case["id"] / "flair.nii.gz").exists()
    assert set(case["provenance"]["input_sha256"]) == {"t1", "t1ce", "t2"}
    assert client.get(f"/api/cases/{case['id']}/report.pdf").content.startswith(b"%PDF")
    assert client.get(f"/api/cases/{case['id']}/volumes/flair.nii.gz").status_code == 404
    mask = nib.load(tmp_path / "cases" / case["id"] / "seg.nii.gz")
    assert client.put(f"/api/cases/{case['id']}/correction", content=mask.to_bytes()).status_code == 200


def test_checkpoint_says_whether_it_supports_missing(tiny_checkpoint, tmp_path):
    import torch

    from backend.model_info import checkpoint_settings, describe_model

    ckpt = torch.load(tiny_checkpoint, weights_only=True)
    ckpt["config"] |= {"supports_missing": True, "inference": {"crop_to_brain": True, "blend": "gaussian"},
                       "postprocess": {"min_component_voxels": 7, "et_min_voxels": 50}}
    torch.save(ckpt, tmp_path / "best_model.pt")
    assert describe_model(tmp_path)["supports_missing"] is True
    settings = checkpoint_settings(tmp_path / "best_model.pt")
    assert settings["inference"] == {"crop": True, "blend": "gaussian"}
    assert (settings["min_component_voxels"], settings["et_min_voxels"], settings["tta"]) == (7, 50, False)


@pytest.mark.parametrize("change", [
    {"study": "v9"}, {"study_date": "5 Ocak"}, {"patient": "x" * 100},
    {"roles": {"flair": "s001", "t1": "s001", "t1ce": "s002", "t2": "s003"}},
    {"roles": {"flair": "s999", "t1": "s001", "t1ce": "s002", "t2": "s003"}},
])
def test_mistakes_in_the_form_keep_the_import(client, study, tmp_path, change):
    opened = send_zip(client, study)
    assert make_case(client, opened, **change).status_code == 400
    assert make_case(client, opened).status_code == 201


def test_two_clicks_make_one_case(app_factory, study):
    client = TestClient(app_factory(background=True))
    opened = send_zip(client, study)
    codes = []
    threads = [threading.Thread(target=lambda: codes.append(make_case(client, opened).status_code)) for _ in range(2)]
    [t.start() for t in threads], [t.join() for t in threads]
    assert sorted(codes) == [201, 404] and len(client.get("/api/cases").json()) == 1
    for _ in range(1200):
        if client.get("/api/cases").json()[0]["status"] in ("done", "failed"):
            break
        time.sleep(0.1)


def test_scans_that_cannot_be_aligned_are_not_analysed(client, tmp_path):
    # The T2 shows another head: the case must fail with the reason, not measure something crooked.
    volumes, affine = raw_study.heads(seed=5)
    own, _ = raw_study.heads()
    names = [(f"x_{m}.nii.gz", gzip.compress(nib.Nifti1Image(
        (volumes if m == "t2" else own)[m].astype(np.float32), affine).to_bytes(), 1)) for m in MODALITIES]
    opened = send(client, *names).json()
    case = client.get(f"/api/cases/{make_case(client, opened).json()['id']}").json()
    assert case["status"] == "failed" and "T2" in case["error"] and case["analysis"] is None
    assert case["preparation"]["source"] == "nifti"
    assert "registration_failed" in [w["code"] for w in case["preparation"]["warnings"]]
    assert [f.name for f in (tmp_path / "cases" / case["id"]).iterdir()] == ["case.json"]
    retry = client.post(f"/api/cases/{case['id']}/analyze")
    assert retry.status_code == 409 and "yeniden yükle" in retry.json()["detail"]
    assert client.delete(f"/api/cases/{case['id']}").status_code == 204


# ---- every ending deletes the raw files --------------------------------------------------------------------
def test_cancel(client, study, tmp_path):
    opened = send_zip(client, study)
    assert len(raw_folders(tmp_path)) == 1
    assert client.delete(f"/api/imports/{opened['id']}").status_code == 204
    assert raw_folders(tmp_path) == []
    assert client.delete(f"/api/imports/{opened['id']}").status_code == 404
    assert make_case(client, opened).status_code == 404


def test_expiry(client, study, tmp_path, monkeypatch):
    opened = send_zip(client, study)
    store = client.app.state.imports
    assert datetime.fromisoformat(opened["expires_at"]) - datetime.now().astimezone() > timedelta(minutes=58)
    store._clock = lambda: datetime.now() + timedelta(minutes=61)
    store.sweep()                                   # what the watching thread does every half minute
    assert raw_folders(tmp_path) == []
    assert make_case(client, opened).status_code == 404


def test_expired_import_goes_without_any_request(app_factory, study, tmp_path, monkeypatch):
    monkeypatch.setattr(imports_module, "CHECK_SECONDS", 0.05)
    client = TestClient(app_factory())
    send_zip(client, study)
    client.app.state.imports._clock = lambda: datetime.now() + timedelta(minutes=61)
    for _ in range(100):
        if not raw_folders(tmp_path):
            break
        time.sleep(0.05)
    assert raw_folders(tmp_path) == []


def test_crash_while_waiting_or_preparing(app_factory, study, tmp_path, monkeypatch):
    app = app_factory()
    client = TestClient(app)
    monkeypatch.setattr(app.state.store, "analyze", lambda case_id: None)      # killed before the job did anything
    case_id = make_case(client, send_zip(client, study)).json()["id"]
    send_zip(client, study)
    assert len(raw_folders(tmp_path)) == 2
    again = TestClient(app_factory())
    assert raw_folders(tmp_path) == []
    case = again.get(f"/api/cases/{case_id}").json()
    assert case["status"] == "failed" and "yeniden yükle" in case["error"]
    assert again.post(f"/api/cases/{case_id}/analyze").status_code == 409


def test_closing_the_program(app_factory, study, tmp_path):
    with TestClient(app_factory()) as client:
        send_zip(client, study)
        assert len(raw_folders(tmp_path)) == 1
    assert raw_folders(tmp_path) == []


def test_unexpected_error_names_no_patient(client, study, tmp_path, monkeypatch, caplog):
    def broken(*_, **__):
        raise RuntimeError(f"bad value {NAME}")

    monkeypatch.setattr("src.prep.pipeline.find_brain", broken)
    case = client.get(f"/api/cases/{make_case(client, send_zip(client, study)).json()['id']}").json()
    assert case["status"] == "failed" and "RuntimeError" in case["error"] and NAME not in json.dumps(case)
    monkeypatch.setattr(imports_module, "scan_folder", broken)
    response = send(client, ("a.zip", study[0].read_bytes()))
    assert response.status_code == 500 and NAME not in response.text + caplog.text
    assert raw_folders(tmp_path) == []


def test_model_failure_after_the_preparation_can_be_retried(client, study, monkeypatch):
    real = cases_module.predict_case
    monkeypatch.setattr(cases_module, "predict_case", lambda *a, **k: 1 / 0)
    case_id = make_case(client, send_zip(client, study)).json()["id"]
    assert client.get(f"/api/cases/{case_id}").json()["status"] == "failed"
    monkeypatch.setattr(cases_module, "predict_case", real)
    client.post(f"/api/cases/{case_id}/analyze")
    case = client.get(f"/api/cases/{case_id}").json()
    assert case["status"] == "done" and case["provenance"]["preparation"]["settings"]


# ---- hostile and unlucky uploads ---------------------------------------------------------------------------------
@pytest.mark.parametrize("files", [
    [("a.txt", b"hello")], [("a.zip", b"PK\x03\x04broken")], [("a", b"")],
])
def test_useless_uploads_are_refused(client, tmp_path, files):
    assert send(client, *files).status_code == 400
    assert raw_folders(tmp_path) == []


@pytest.mark.parametrize("body, kind", [
    (b"", "multipart/form-data; boundary=x"), (b"--x\r\nnonsense", "multipart/form-data; boundary=x"),
    (b"{}", "application/json"), (b"--y--\r\n", "multipart/form-data; boundary=x"),
    (b'--x\r\nContent-Disposition: form-data; name="files"; filename="a"\r\n\r\ncut off', "multipart/form-data; boundary=x"),
    (b'--x\r\nContent-Disposition: form-data; name="files"; filename="' + b"a" * 20000, "multipart/form-data; boundary=x"),
    (b'--x\r\nContent-Disposition: form-data; name="n"\r\n\r\n' + b"a" * 5000, "multipart/form-data; boundary=x"),
])
def test_broken_forms_are_refused(client, tmp_path, body, kind):
    assert client.post("/api/imports", content=body, headers={"Content-Type": kind}).status_code == 400
    assert raw_folders(tmp_path) == []


def test_file_names_cannot_leave_the_folder(client, tmp_path):
    image = nib.Nifti1Image(np.ones((20, 20, 20), np.int16), np.eye(4)).to_bytes()
    opened = send(client, ("../../../evil_t1.nii", image), ("..\\..\\evil_t2.nii", image)).json()
    assert [s["label"] for s in opened["studies"][0]["series"]] == ["evil_t1.nii", "evil_t2.nii"]
    assert not [p for p in tmp_path.rglob("*evil*")]


def test_limits(client, tmp_path, monkeypatch):
    monkeypatch.setattr(uploads_module, "MAX_FILES", 3)
    assert send(client, *[(f"{n}", b"x") for n in range(4)]).status_code == 400
    monkeypatch.setattr(uploads_module, "MAX_FILE_BYTES", 10)
    assert send(client, ("a", b"x" * 11)).status_code == 400
    assert raw_folders(tmp_path) == []


def test_body_limit_is_larger_only_where_studies_arrive(tiny_checkpoint, tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "MAX_BODY_BYTES", 1000)
    monkeypatch.setattr(app_module, "MAX_STUDY_BYTES", 5000)
    client = TestClient(create_app(cases_dir=tmp_path / "cases", models_dir=tmp_path, background=False))
    big, huge = [("files", ("a", b"x" * 2000))], [("files", ("a", b"x" * 6000))]
    assert client.post("/api/cases", files=big).status_code == 413
    assert client.post("/api/imports", files=big).status_code == 400           # read, but no image in it
    assert client.post("/api/imports", files=huge).status_code == 413

    def unannounced():
        for _ in range(10):
            yield b"x" * 1000

    assert client.post("/api/imports", content=unannounced(),
                       headers={"Content-Type": "multipart/form-data; boundary=x"}).status_code in (400, 413)
    assert raw_folders(tmp_path) == []


def test_other_sites_cannot_import(client, study):
    response = client.post("/api/imports", files=[("files", ("a", b"x"))], headers={"Origin": "https://evil.example"})
    assert response.status_code == 403


@pytest.mark.parametrize("where", ["receiving", "unpacking"])
def test_full_disk_is_said_and_leaves_nothing(client, study, tmp_path, monkeypatch, where):
    def full(*_, **__):
        raise OSError(errno.ENOSPC, "No space left on device")

    if where == "receiving":
        monkeypatch.setattr(uploads_module._Receiver, "part_data", full)
    else:
        monkeypatch.setattr("src.prep.dicom.shutil.disk_usage", lambda _: shutil._ntuple_diskusage(10, 10, 0))
    response = send(client, ("a.zip", study[0].read_bytes()))
    assert response.status_code == 507 and "yer kalmadı" in response.json()["detail"]
    assert raw_folders(tmp_path) == []


def test_full_disk_during_the_preparation(client, study, tmp_path, monkeypatch):
    def full(*_, **__):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr("src.prep.pipeline._save", full)
    case = client.get(f"/api/cases/{make_case(client, send_zip(client, study)).json()['id']}").json()
    assert case["status"] == "failed" and "yer kalmadı" in case["error"]
    assert raw_folders(tmp_path) == []


def test_forgotten_imports_do_not_pile_up(client, tmp_path):
    image = nib.Nifti1Image(np.ones((20, 20, 20), np.int16), np.eye(4)).to_bytes()
    ids = [send(client, ("a_t1.nii", image)).json()["id"] for _ in range(imports_module.MAX_OPEN + 2)]
    assert len(raw_folders(tmp_path)) == imports_module.MAX_OPEN
    assert client.delete(f"/api/imports/{ids[0]}").status_code == 404
    assert client.delete(f"/api/imports/{ids[-1]}").status_code == 204


def test_progress_goes_through_the_stages(app_factory, study, monkeypatch):
    app = app_factory()
    client, seen = TestClient(app), []
    real = app.state.store._show_progress
    monkeypatch.setattr(app.state.store, "_show_progress",
                        lambda case_id, stage, **count: (seen.append((stage, count)), real(case_id, stage, **count)))
    make_case(client, send_zip(client, study))
    stages = list(dict.fromkeys(stage for stage, _ in seen))
    assert stages == ["import", "brain", "align", "prepare", "model", "measure"]
    assert seen[0][1] == {"done": 0, "total": 10}


def test_the_old_form_still_works(client, fake_brats_dir):
    paths = dict(zip(MODALITIES, find_cases(fake_brats_dir)[0]["image"]))
    response = client.post("/api/cases", files={m: (f"{m}.nii.gz", open(p, "rb")) for m, p in paths.items()})
    assert response.status_code == 201 and response.json()["preparation"] is None


# ---- hostile and unusual input ---------------------------------------------------------------------------
def test_expiry_also_holds_after_a_failed_form(tmp_path, monkeypatch):
    """The cleaning thread stops when nothing is open. An import that is handed back must start it again."""
    monkeypatch.setattr(imports_module, "CHECK_SECONDS", 0.02)
    clock = [datetime(2026, 1, 1)]
    store = imports_module.ImportStore(tmp_path, clock=lambda: clock[0])
    folder = store.new_folder()
    nib.save(nib.Nifti1Image(np.ones((20, 20, 20), np.int16), np.eye(4)), folder / "a.nii")
    opened = store.open(folder, {folder / "a.nii": "a.nii"})
    item, watcher = store.take(opened["id"]), store._watcher
    watcher.join(10)
    assert not watcher.is_alive()
    store.give_back(item)
    clock[0] += timedelta(hours=2)
    for _ in range(500):
        if not folder.exists():
            break
        time.sleep(0.02)
    assert not folder.exists()


def test_nifti_with_a_giant_header_extension_does_not_fill_the_memory(tmp_path):
    """200 MB of "extension" in a file of 200 kB; nibabel would read it whole to show the header."""
    import tracemalloc

    header = nib.Nifti1Header()
    header.set_data_shape((32, 32, 32))
    header["vox_offset"], header["magic"] = 200_000_000, b"n+1"
    path = tmp_path / "x.nii.gz"
    with gzip.open(path, "wb", 1) as out:
        out.write(header.binaryblock + b"\1\0\0\0" + np.array([199_999_648, 6], "<i4").tobytes())
        for _ in range(200):
            out.write(bytes(1_000_000))
    tracemalloc.start()
    volume = imports_module._raw_volume(path, "n1", "x.nii.gz")
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert "okunamadı" in volume.problem and peak < 20_000_000


def test_side_and_volume_of_a_sagittal_acquisition(client, tmp_path):
    """From raw sagittal DICOM to the sentence, the FHIR text and the DICOM SEG: the patient's right stays right."""
    hd = pytest.importorskip("highdicom")
    volumes, _ = raw_study.heads()              # voxel (i, j, k) lies at LPS -95 + 2 (i, j, k)
    folder = tmp_path / "sagittal"
    folder.mkdir()
    frame, visit = generate_uid(), generate_uid()
    for number, role in enumerate(MODALITIES, start=1):
        volume, series = np.clip(volumes[role], 0, 60000), generate_uid()
        for n in range(volume.shape[0]):
            write_slice(folder / f"{role}{n:03d}", volume[n, :, ::-1].T, (-95 + 2 * n, -95, 95), (0, 1, 0, 0, 0, -1), (2, 2),
                        series=series, SeriesDescription=role, SeriesNumber=number, InstanceNumber=n + 1,
                        StudyInstanceUID=visit, FrameOfReferenceUID=frame, StudyID="", StudyTime="", AccessionNumber="",
                        ReferringPhysicianName="", PatientSex="", Manufacturer="", ImageType=["ORIGINAL", "PRIMARY", "M"],
                        ScanningSequence="SE", SequenceVariant="NONE", ScanOptions="", MRAcquisitionType="2D",
                        EchoTrainLength=1, PositionReferenceIndicator="", **raw_study.TIMING[role])
    packed = raw_study.zipped(folder, tmp_path / "s.zip").read_bytes()
    case_id = make_case(client, send(client, ("s.zip", packed)).json()).json()["id"]
    case = client.get(f"/api/cases/{case_id}").json()
    # The box lies around RAS (25, 10, 5) mm, 24 x 20 x 16 mm: 25 mm to the patient's right.
    assert case["status"] == "done" and case["summary"].startswith("Sağ hemisferde")
    assert case["analysis"]["volumes_cm3"]["WT"] == pytest.approx(7.68, abs=0.01)
    bundle = client.get(f"/api/cases/{case_id}/export.fhir.json").json()
    report = next(e["resource"] for e in bundle["entry"] if e["resource"]["resourceType"] == "DiagnosticReport")
    assert "Sağ hemisferde" in report["conclusion"] and "Sol" not in report["conclusion"]
    response = client.post(f"/api/cases/{case_id}/dicom", files=[("files", ("s.zip", packed))])
    drawn = hd.seg.segread(io.BytesIO(response.content)).get_volume(combine_segments=True)
    middle = nib.affines.apply_affine(drawn.affine, np.argwhere(drawn.array)).mean(axis=0)
    assert np.abs(middle - [-25, -10, 5]).max() < 2             # DICOM: x grows to the patient's left
