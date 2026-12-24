"""Change maps and hospital files over the API, on synthetic heads made from raw DICOM."""

import io
import json
import re
import shutil
import threading
import time
import zipfile

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("monai")
nib = pytest.importorskip("nibabel")
hd = pytest.importorskip("highdicom")
import pydicom  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from scipy import ndimage  # noqa: E402

import backend.app as app_module  # noqa: E402
import backend.cases as cases_module  # noqa: E402
import backend.change_maps as change_module  # noqa: E402
from backend.app import create_app  # noqa: E402
from tests import raw_study  # noqa: E402
from tests.test_imports import make_case, raw_folders, send  # noqa: E402


@pytest.fixture(scope="module")
def studies(tmp_path_factory):
    """ZIPs: the patient's study, and another patient scanned with exactly the same protocol."""
    root = tmp_path_factory.mktemp("studies")
    result = {}
    for name, seed in (("own", 1), ("other", 5)):
        raw_study.write_study(root / name, seed=seed)
        result[name] = raw_study.zipped(root / name, root / f"{name}.zip").read_bytes()
    raw_study.write_study(root / "sparse", sequences=("t1ce",), step=2)
    result["sparse"] = raw_study.zipped(root / "sparse", root / "sparse.zip").read_bytes()
    return result


@pytest.fixture(scope="module")
def finished(studies, tiny_checkpoint, tmp_path_factory):
    """A case folder with two finished cases of one patient (made once; every test gets a copy)."""
    root = tmp_path_factory.mktemp("finished")
    (root / "models").mkdir()
    shutil.copy(tiny_checkpoint, root / "models" / "best_model.pt")
    with pytest.MonkeyPatch.context() as patch:
        raw_study.use_true_brain(patch)
        raw_study.use_known_model(patch, cases_module)
        client = TestClient(create_app(cases_dir=root / "cases", models_dir=root / "models", background=False))
        ids = []
        for date in ("2026-01-05", "2026-04-05"):
            opened = send(client, ("a.zip", studies["own"])).json()
            ids.append(make_case(client, opened, study_date=date).json()["id"])
            assert client.get(f"/api/cases/{ids[-1]}").json()["status"] == "done"
    return root, ids


@pytest.fixture
def app_factory(finished, tmp_path):
    shutil.copytree(finished[0] / "cases", tmp_path / "cases", ignore=shutil.ignore_patterns(".kilit"))
    shutil.copytree(finished[0] / "models", tmp_path / "models")
    return lambda background=False: create_app(cases_dir=tmp_path / "cases", models_dir=tmp_path / "models",
                                               background=background)


@pytest.fixture
def client(app_factory):
    return TestClient(app_factory())


def ask(client, ids):
    return client.post("/api/change", json={"earlier": ids[0], "later": ids[1]})


def grow(client, case_id):
    """Correct a case: 5 more slices of oedema on one side of the box (24 x 20 x 5 mm = 2.4 cm³)."""
    path = client.app.state.store.case_dir(case_id) / "seg.nii.gz"
    image = nib.load(path, mmap=False)
    labels = np.asarray(image.dataobj).copy()
    top = int(np.argwhere(labels)[:, 2].max())
    labels[:, :, top + 1:top + 6] = 2 * (labels[:, :, top:top + 1] > 0)
    response = client.put(f"/api/cases/{case_id}/correction", content=nib.Nifti1Image(labels, image.affine).to_bytes())
    assert response.status_code == 200, response.text


def map_folders(tmp_path):
    return sorted(p.name for p in (tmp_path / "cases").glob("*/degisim-*"))


# ---- change maps -------------------------------------------------------------------------------------
def test_map_of_a_known_growth(client, finished, tmp_path):
    ids = finished[1]
    grow(client, ids[1])
    response = ask(client, ids)
    assert response.status_code == 202
    record = response.json()
    assert {"key", "status", "earlier", "later", "result", "error"} <= set(record)
    assert record["status"] == "done" and (record["earlier"], record["later"]) == tuple(ids) and record["error"] is None
    result = record["result"]
    assert result["registration"]["ok"] and result["registration"]["shift_mm"] < 0.1
    assert result["reference_role"] == "t1ce"
    assert result["regions"]["WT"]["grown_cm3"] == pytest.approx(2.4, abs=0.05)
    assert result["regions"]["WT"]["shrunk_cm3"] == pytest.approx(0, abs=0.05)
    assert client.get(f"/api/change/{record['key']}").json() == record
    # Kept in the later case.
    assert (tmp_path / "cases" / ids[1] / f"degisim-{record['key']}" / "change.nii.gz").is_file()

    for name in ("change", "change_et", "earlier_aligned"):
        content = client.get(f"/api/change/{record['key']}/volumes/{name}.nii.gz")
        assert content.status_code == 200
        (tmp_path / "x.nii.gz").write_bytes(content.content)
        assert nib.load(tmp_path / "x.nii.gz").shape == tuple(client.get(f"/api/cases/{ids[1]}").json()["shape"])
    for bad in ("kayit.json", "seg.nii.gz", "..%2fcase.json"):
        assert client.get(f"/api/change/{record['key']}/volumes/{bad}").status_code == 404
    for bad in ("x", "0" * 24, "..", "*" * 24):
        assert client.get(f"/api/change/{bad}").status_code == 404


def test_second_request_and_restart_use_the_stored_map(client, app_factory, finished, monkeypatch):
    first = ask(client, finished[1]).json()
    monkeypatch.setattr(change_module, "change_map", lambda *_: 1 / 0)
    assert ask(client, finished[1]).json() == first
    assert TestClient(app_factory()).get(f"/api/change/{first['key']}").json() == first


@pytest.mark.parametrize("which", [0, 1])
def test_correction_makes_a_new_key_and_removes_the_old_map(client, finished, tmp_path, which):
    old = ask(client, finished[1]).json()["key"]
    grow(client, finished[1][which])
    assert map_folders(tmp_path) == [] and client.get(f"/api/change/{old}").status_code == 404
    new = ask(client, finished[1]).json()["key"]
    assert new != old
    client.delete(f"/api/cases/{finished[1][which]}/correction")
    assert map_folders(tmp_path) == [] and client.get(f"/api/change/{new}").status_code == 404
    assert ask(client, finished[1]).json()["key"] == old        # back to the model's own drawings


@pytest.mark.parametrize("which", [0, 1])
def test_deleting_either_case_deletes_the_map(client, finished, tmp_path, which):
    key = ask(client, finished[1]).json()["key"]
    assert client.delete(f"/api/cases/{finished[1][which]}").status_code == 204
    assert map_folders(tmp_path) == [] and client.get(f"/api/change/{key}").status_code == 404


@pytest.mark.parametrize("event", ["correct", "delete earlier", "delete later"])
def test_change_during_the_run_is_noticed(app_factory, finished, tmp_path, monkeypatch, event):
    client, ids = TestClient(app_factory(background=True)), finished[1]
    reached, release = threading.Event(), threading.Event()
    real = change_module.change_map

    def slow(*args):
        reached.set()
        release.wait(30)
        return real(*args)

    monkeypatch.setattr(change_module, "change_map", slow)
    started = ask(client, ids).json()
    assert started["status"] == "running" and started["result"] is None
    assert reached.wait(30)
    assert ask(client, ids).json()["key"] == started["key"]     # not started twice
    if event == "correct":
        grow(client, ids[0])
    else:
        assert client.delete(f"/api/cases/{ids['later' in event]}").status_code == 204
    release.set()
    for _ in range(600):
        record = client.get(f"/api/change/{started['key']}").json()
        if record["status"] != "running":
            break
        time.sleep(0.1)
    assert record["status"] == "failed" and "Yeniden başlat" in record["error"]
    assert map_folders(tmp_path) == []
    for _ in range(100):
        if not raw_folders(tmp_path):
            break
        time.sleep(0.05)
    assert raw_folders(tmp_path) == []                          # the working copies are gone as well


def test_registration_waits_for_the_analysis_lock(app_factory, finished, monkeypatch):
    """Registration sets a process-wide thread count, so it must never run next to a preparation or the model."""
    app = app_factory(background=True)
    client, called = TestClient(app), threading.Event()
    monkeypatch.setattr(change_module, "change_map", lambda *_: called.set() or 1 / 0)
    with app.state.store.one_at_a_time():
        key = ask(client, finished[1]).json()["key"]
        assert not called.wait(0.5) and client.get(f"/api/change/{key}").json()["status"] == "running"
    assert called.wait(30)
    for _ in range(100):
        record = client.get(f"/api/change/{key}").json()
        if record["status"] == "failed":
            break
        time.sleep(0.05)
    assert record["status"] == "failed" and record["error"]
    # A failure is not for ever: asking again starts again.
    called.clear()
    assert ask(client, finished[1]).json()["status"] == "running" and called.wait(30)


@pytest.mark.parametrize("event", ["fails at once", "deleted at once"])
def test_the_answer_to_start_does_not_race_with_the_job(app_factory, finished, monkeypatch, event):
    """The job may be over before the answer is written: it must still say "started", not "failed" or 404."""
    app = app_factory(background=True)
    client = TestClient(app)

    class RunsFirst(threading.Thread):
        def start(self):
            super().start()
            self.join()
            if event == "deleted at once":
                app.state.store.delete(finished[1][0])

    if event == "fails at once":
        monkeypatch.setattr(change_module, "change_map", lambda *_: 1 / 0)
    monkeypatch.setattr(app_module, "threading", type("fake", (), {"Thread": RunsFirst}))
    response = ask(client, finished[1])
    assert response.status_code == 202 and response.json()["status"] == "running"


def test_a_map_that_was_only_half_deleted_is_made_again(client, finished, tmp_path):
    """Windows keeps files that are open: the record may stay behind without its pictures."""
    first = ask(client, finished[1]).json()
    folder = tmp_path / "cases" / finished[1][1] / f"degisim-{first['key']}"
    (folder / "change_et.nii.gz").unlink()
    assert client.get(f"/api/change/{first['key']}").status_code == 404
    assert client.get(f"/api/cases/{finished[1][1]}/report.pdf?compare={finished[1][0]}").status_code == 200
    assert ask(client, finished[1]).json()["status"] == "done" and (folder / "change_et.nii.gz").is_file()


def test_another_head_is_refused_with_the_reason(client, finished, tmp_path):
    ids = finished[1]
    volumes, affine = raw_study.heads(seed=5)
    folder = tmp_path / "cases" / ids[0]
    stored = nib.load(folder / "t1ce.nii.gz", mmap=False)
    index = np.stack(np.meshgrid(*[np.arange(n) for n in stored.shape], indexing="ij"), axis=-1)
    old = np.moveaxis(nib.affines.apply_affine(np.linalg.inv(affine) @ stored.affine, index), -1, 0)
    other = ndimage.map_coordinates(volumes["t1ce"], old, order=1) * (np.asarray(stored.dataobj) > 0)
    nib.save(nib.Nifti1Image(other.astype(np.float32), stored.affine), folder / "t1ce.nii.gz")
    record = ask(client, ids).json()
    assert record["status"] == "refused" and "üst üste" in record["error"]
    assert record["result"]["regions"] is None and record["result"]["registration"]["ok"] is False
    assert client.get(f"/api/change/{record['key']}/volumes/change.nii.gz").status_code == 404
    assert client.get(f"/api/change/{record['key']}").json() == record
    pdf = client.get(f"/api/cases/{ids[1]}/report.pdf?compare={ids[0]}")
    assert pdf.status_code == 200


def test_pairs_that_make_no_sense(client, finished):
    a, b = finished[1]
    assert ask(client, (a, a)).status_code == 400
    assert ask(client, (b, a)).status_code == 400               # the wrong way round in time
    assert ask(client, (a, "yok")).status_code == 404
    assert client.post("/api/change", json={"earlier": a}).status_code == 422


def test_leftovers_of_a_crash_are_removed(app_factory, finished, tmp_path):
    (tmp_path / "cases" / ".yukleme-abc").mkdir()
    (tmp_path / "cases" / ".yukleme-abc" / "earlier.nii.gz").write_bytes(b"x")
    app_factory()
    assert raw_folders(tmp_path) == []


def test_pdf_shows_preparation_and_map(client, finished, monkeypatch):
    import backend.report as report

    said = []
    real = report._Report.paragraph
    monkeypatch.setattr(report._Report, "paragraph", lambda self, text, *a, **k: (said.append(text), real(self, text, *a, **k)))
    ids = finished[1]
    grow(client, ids[1])
    without = client.get(f"/api/cases/{ids[1]}/report.pdf?compare={ids[0]}").content
    assert "Görüntü hazırlığı" in said and "Değişim haritası" not in said and any("registrasyon yok" in t for t in said)
    ask(client, ids)
    said.clear()
    with_map = client.get(f"/api/cases/{ids[1]}/report.pdf?compare={ids[0]}").content
    assert "Değişim haritası" in said and any("Belirsizlik: tümör kenarının 1 mm" in t for t in said)
    assert not any("registrasyon yok" in t or "hizalanmadı" in t for t in said)
    pictures = [content.count(b"/Subtype /Image") for content in (without, with_map)]
    assert pictures[1] >= pictures[0] + 2


@pytest.mark.parametrize("which", [0, 1])
def test_a_correction_during_the_pdf_never_mixes_two_drawings(client, finished, monkeypatch, which):
    ids, real, built = finished[1], app_module.build_report, []
    ask(client, ids)

    def build(case, folder, **kwargs):
        if not built:
            grow(client, ids[which])        # also deletes the change map that was just looked up
        built.append((case, kwargs))
        return real(case, folder, **kwargs)

    monkeypatch.setattr(app_module, "build_report", build)
    response = client.get(f"/api/cases/{ids[1]}/report.pdf?compare={ids[0]}")
    assert response.status_code == 200 and len(built) == 2
    case, kwargs = built[-1]
    assert (case if which else kwargs["other"])["correction"]["revision"] == 1 and kwargs["change"] is None

    built.clear()
    monkeypatch.setattr(app_module, "build_report", lambda *a, **k: grow(client, ids[which]) or b"%PDF")
    assert client.get(f"/api/cases/{ids[1]}/report.pdf?compare={ids[0]}").status_code == 409
    monkeypatch.setattr(app_module, "build_report", lambda *a, **k: client.delete(f"/api/cases/{ids[which]}") and real(*a, **k))
    assert client.get(f"/api/cases/{ids[1]}/report.pdf?compare={ids[0]}").status_code == 404


def test_deleting_a_case_while_something_works_on_it(client, finished, studies, monkeypatch):
    """The answer is "not found", not "server error"."""
    ids, store = finished[1], client.app.state.store
    mask = (store.case_dir(ids[0]) / "seg.nii.gz").read_bytes()
    monkeypatch.setattr(cases_module, "read_scan", lambda *a, real=cases_module.read_scan: (store.delete(ids[0]), real(*a))[1])
    assert client.put(f"/api/cases/{ids[0]}/correction", content=mask).status_code == 404
    monkeypatch.undo()
    monkeypatch.setattr(app_module, "sort_files", lambda *a, real=app_module.sort_files: (store.delete(ids[1]), real(*a))[1])
    assert dicom(client, ids[1], ("a.zip", studies["own"]), format="seg").status_code == 404


# ---- FHIR and DICOM ----------------------------------------------------------------------------------------
def test_fhir_file(client, finished):
    response = client.get(f"/api/cases/{finished[1][0]}/export.fhir.json")
    assert response.headers["content-type"].startswith("application/fhir+json")
    assert re.search(r'filename="neurascan-.*\.fhir\.json"', response.headers["content-disposition"])
    bundle = response.json()
    assert bundle["resourceType"] == "Bundle" and "P1" not in json.dumps(bundle)
    assert client.get("/api/cases/yok/export.fhir.json").status_code == 404


def dicom(client, case_id, *files, **form):
    return client.post(f"/api/cases/{case_id}/dicom", data=form, files=[("files", f) for f in files])


def test_seg_lies_on_the_scan_the_case_was_made_from(client, finished, studies, tmp_path):
    case_id = finished[1][0]
    before = sorted(p.name for p in (tmp_path / "cases").rglob("*"))
    response = dicom(client, case_id, ("a.zip", studies["own"]), format="seg")
    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == "application/dicom" and "-seg.dcm" in response.headers["content-disposition"]
    seg = hd.seg.segread(io.BytesIO(response.content))
    assert str(seg.PatientName).startswith(raw_study.NAME)           # as DICOM demands; the screen says so first
    # Of four series on one and the same grid it must name the T1ce.
    with zipfile.ZipFile(io.BytesIO(studies["own"])) as archive:
        name = next(n for n in archive.namelist() if "_t1ce_" in n)
        source = pydicom.dcmread(io.BytesIO(archive.read(name)))
    assert seg.ReferencedSeriesSequence[0].SeriesInstanceUID == source.SeriesInstanceUID
    # 24 x 20 x 16 mm on 2 mm voxels, half a voxel of rounding on each side.
    total = sum(np.count_nonzero(seg.get_volume(segment_numbers=[n], combine_segments=False).array) for n in (1, 2, 3)
                if n in seg.segment_numbers) * 8 / 1000
    assert total == pytest.approx(7.68, rel=0.2)
    assert sorted(p.name for p in (tmp_path / "cases").rglob("*")) == before


def test_sr_comes_with_the_seg_it_points_to(client, finished, studies):
    response = dicom(client, finished[1][0], ("a.zip", studies["own"]), format="sr")
    assert response.status_code == 200 and response.headers["content-type"] == "application/zip"
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        assert archive.namelist() == ["neurascan-seg.dcm", "neurascan-sr.dcm"]
        seg, sr = (pydicom.dcmread(io.BytesIO(archive.read(n))) for n in archive.namelist())
    assert str(seg.SOPInstanceUID) in str(sr) and sr.Modality == "SR"


@pytest.mark.parametrize("which, why", [("other", "başka bir hasta"), ("sparse", "ölçüldüğü seri yok")])
def test_a_study_that_is_not_the_source_is_refused(client, finished, studies, tmp_path, which, why):
    """``other`` lies on exactly the same grid: only its grey values tell."""
    response = dicom(client, finished[1][0], ("a.zip", studies[which]), format="seg")
    assert response.status_code == 400 and why in response.json()["detail"]
    assert raw_folders(tmp_path) == []


def test_wrong_requests(client, finished, studies, tmp_path):
    case_id = finished[1][0]
    assert dicom(client, case_id, ("a.zip", studies["own"]), format="pdf").status_code == 400
    assert dicom(client, case_id, ("a.txt", b"hello"), format="seg").status_code == 400
    assert dicom(client, "yok", ("a.txt", b"hello"), format="seg").status_code == 404
    sample = client.post("/api/cases/sample").json()["id"]
    response = dicom(client, sample, ("a.zip", studies["own"]), format="seg")
    assert response.status_code == 400 and "hazır" in response.json()["detail"]
    assert raw_folders(tmp_path) == []
