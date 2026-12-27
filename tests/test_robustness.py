"""Things that go wrong outside the program: half copied files, archives it cannot open, damaged records, busy files."""

import gzip
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("monai")
nib = pytest.importorskip("nibabel")
from fastapi.testclient import TestClient  # noqa: E402

import backend.cases as cases_module  # noqa: E402
import src.patience as patience  # noqa: E402
from backend.app import create_app  # noqa: E402
from backend import __main__ as launcher  # noqa: E402
from backend.cases import CaseStore, explain  # noqa: E402
from backend.folder_lock import cloud_service  # noqa: E402
from backend.model_info import describe_model  # noqa: E402
from backend.scans import read_scan  # noqa: E402
from src.brats.data import MODALITIES, find_cases  # noqa: E402
from tests.test_storage_safety import _finished_case  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def client(tiny_checkpoint, tmp_path):
    (tmp_path / "models").mkdir()
    shutil.copy(tiny_checkpoint, tmp_path / "models" / "best_model.pt")
    return TestClient(create_app(cases_dir=tmp_path / "cases", models_dir=tmp_path / "models", background=False))


def upload(client, paths):
    files = {m: (f"{m}.nii.gz", Path(p).read_bytes(), "application/gzip") for m, p in zip(MODALITIES, paths)}
    return client.post("/api/cases", files=files)


def send(client, *files):
    return client.post("/api/imports", files=[("files", (name, content)) for name, content in files])


def without_orientation(raw):
    """The same uncompressed NIfTI-1 file with qform_code and sform_code 0 (nibabel would not write that)."""
    return raw[:252] + bytes(4) + raw[256:]


def volume_bytes(orientation=True, shape=(30, 30, 30)):
    image = nib.Nifti1Image(np.random.default_rng(0).integers(1, 900, shape).astype(np.int16), np.eye(4))
    raw = image.to_bytes()
    return gzip.compress(raw if orientation else without_orientation(raw))


# ---- the model file ---------------------------------------------------------------------------
@pytest.mark.parametrize("damage", [
    lambda raw: raw[:len(raw) // 2], lambda raw: b"", lambda raw: b"<!DOCTYPE html><title>Giris</title>",
])
def test_a_damaged_model_file_is_named_before_anything_is_uploaded(client, tmp_path, fake_brats_dir, damage):
    path = tmp_path / "models" / "best_model.pt"
    whole = path.read_bytes()
    path.write_bytes(damage(whole))
    info = client.get("/api/model").json()
    assert not info["available"] and "best_model.pt" in info["problem"] and "yeniden kopyala" in info["problem"]
    answer = upload(client, find_cases(fake_brats_dir)[0]["image"])
    assert answer.status_code == 503 and answer.json()["detail"] == info["problem"]
    assert client.get("/api/cases").json() == []

    path.write_bytes(whole)                 # copied again: works without a restart
    assert client.get("/api/model").json()["available"] and describe_model(tmp_path / "models")["problem"] is None


def test_an_unknown_failure_is_introduced_in_turkish():
    assert explain(RuntimeError("shape mismatch")) == \
        "Analiz beklenmeyen bir hatayla durdu (RuntimeError: shape mismatch)."


# ---- stored cases ---------------------------------------------------------------------------
@pytest.mark.parametrize("damage", [
    lambda c: c.update(analysis=None), lambda c: c["analysis"].pop("volumes_cm3"),
    lambda c: c["analysis"]["volumes_cm3"].update(ET=None), lambda c: c["analysis"].update(lesions=None),
    lambda c: c["analysis"]["diameters_mm"].pop("long"), lambda c: c["analysis"].pop("has_tumor"),
    lambda c: c.update(warnings={"code": "x"}), lambda c: c.update(patient=7), lambda c: c.update(correction={"file": "x"}),
])
def test_a_case_with_missing_measurements_is_shown_as_damaged(client, tmp_path, damage):
    folder = _finished_case(tmp_path / "cases")
    _finished_case(tmp_path / "cases", "vaka-2")
    case = json.loads((folder / "case.json").read_text(encoding="utf-8"))
    damage(case)
    (folder / "case.json").write_text(json.dumps(case), encoding="utf-8")

    assert client.get("/api/cases/vaka-1").json()["broken"]
    for path in ("/api/cases", "/api/compare?a=vaka-1&b=vaka-2", "/api/timeline?patient=X", "/api/cases/vaka-1/export.json",
                 "/api/cases/vaka-1/report.pdf", "/api/cases/vaka-2/report.pdf?compare=vaka-1"):
        assert client.get(path).status_code < 500, path
    assert client.delete("/api/cases/vaka-1").status_code == 204


# ---- NIfTI ------------------------------------------------------------------------------------
def test_a_half_copied_file_is_refused_while_it_can_still_be_fetched_again(client):
    whole = volume_bytes()
    opened = send(client, ("a_t1.nii.gz", whole), ("a_t2.nii.gz", whole[:len(whole) // 2]),
                  ("a_flair.nii", gzip.decompress(whole)[:-2000])).json()
    (visit,) = opened["studies"]
    problems = {s["label"]: s["problem"] for s in visit["series"]}
    assert problems["a_t1.nii.gz"] is None
    assert "eksik" in problems["a_t2.nii.gz"] and "eksik" in problems["a_flair.nii"]
    assert visit["guess"]["t1"] and not visit["guess"]["t2"] and not visit["guess"]["flair"]


def test_a_file_that_hides_left_and_right_is_marked_everywhere(client, tmp_path, fake_brats_dir):
    path = tmp_path / "t1.nii.gz"
    path.write_bytes(volume_bytes(orientation=False))
    assert not read_scan(path, "T1").placed
    path.write_bytes(volume_bytes())
    assert read_scan(path, "T1").placed

    opened = send(client, ("a_t1.nii.gz", volume_bytes(orientation=False)), ("a_t2.nii.gz", volume_bytes())).json()
    warned = {s["label"]: [w["code"] for w in s["warnings"]] for s in opened["studies"][0]["series"]}
    assert warned == {"a_t1.nii.gz": ["no_orientation"], "a_t2.nii.gz": []}

    paths = []
    for source in find_cases(fake_brats_dir)[0]["image"]:
        paths.append(tmp_path / f"yonsuz-{len(paths)}.nii.gz")
        paths[-1].write_bytes(gzip.compress(without_orientation(nib.load(source).to_bytes())))
    case = upload(client, paths).json()
    (warning,) = [w for w in case["warnings"] if w["code"] == "no_orientation"]
    assert warning["level"] == "strong" and "FLAIR, T1, T1ce, T2" in warning["message"]


@pytest.mark.parametrize("as_zip", [True, False])
def test_two_prepared_visits_with_the_same_names_are_told_apart_by_folder(client, as_zip):
    files = [(f"hasta/{visit}/{m}.nii.gz", volume_bytes()) for visit in ("1_onceki", "2_sonraki") for m in MODALITIES]
    if as_zip:
        packed = io.BytesIO()
        with zipfile.ZipFile(packed, "w") as z:
            for name, content in files:
                z.writestr(name, content)
        files = [("cift.zip", packed.getvalue())]
    opened = send(client, *files).json()
    assert [s["label"] for s in opened["studies"]] == ["1_onceki", "2_sonraki"]
    keys = [[g["key"] for g in s["guess"].values()] for s in opened["studies"]]
    assert all(len(set(k)) == 4 for k in keys) and not set(keys[0]) & set(keys[1])
    assert {s["label"] for s in opened["studies"][0]["series"]} == {f"{m}.nii.gz" for m in MODALITIES}


def test_one_folder_per_sequence_is_still_one_visit(client):
    opened = send(client, *[(f"hasta/{m}/x_{m}.nii.gz", volume_bytes()) for m in MODALITIES]).json()
    (visit,) = opened["studies"]
    assert visit["label"] is None and all(visit["guess"].values())


# ---- archives ---------------------------------------------------------------------------------
def test_archives_that_cannot_be_opened_are_explained(client):
    inner, outer = io.BytesIO(), io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        z.writestr("a.dcm", b"x" * 500)
    with zipfile.ZipFile(outer, "w") as z:
        z.writestr("ic.zip", inner.getvalue())
    for name, content, hint in (("mr.rar", b"Rar!\x1a\x07\x01\x00" + b"x" * 500, "RAR"),
                                ("mr.7z", b"7z\xbc\xaf\x27\x1c" + b"x" * 500, "7z"), ("mr.zip", outer.getvalue(), "içteki zip")):
        answer = send(client, (name, content))
        assert answer.status_code == 400 and hint.lower() in answer.json()["detail"].replace("İ", "i").lower(), answer.text


# ---- files held by another program (Windows) ------------------------------------------------------
class _Held:
    """An action that fails like Windows does while a virus scanner has the file open."""

    def __init__(self, action, times, winerror=32):
        self.action, self.left, self.winerror, self.calls = action, times, winerror, 0

    def __call__(self, *args):
        self.calls += 1
        if self.left:
            self.left -= 1
            error = PermissionError(13, "in use")
            if self.winerror:
                error.winerror = self.winerror
            raise error
        return self.action(*args)


def test_a_file_in_use_is_tried_again_but_not_forever(monkeypatch):
    monkeypatch.setattr(patience, "PAUSES", (0, 0, 0))
    assert patience.patiently(_Held(lambda x: x + 1, 3), 1) == 2
    with pytest.raises(PermissionError):
        patience.patiently(_Held(int, 4), 1)
    no_rights = _Held(int, 1, winerror=None)
    with pytest.raises(PermissionError):
        patience.patiently(no_rights, 1)
    assert no_rights.calls == 1


def test_a_scanner_that_holds_the_record_does_not_cost_the_case(tmp_path, monkeypatch):
    monkeypatch.setattr(patience, "PAUSES", (0, 0, 0))
    _finished_case(tmp_path)
    store = CaseStore(tmp_path, tmp_path)
    held = {}

    def sometimes_held(action, *args):
        name = getattr(action, "__name__", "")
        held[name] = held.get(name, 0) + 1
        return patience.patiently(_Held(action, 2), *args)

    monkeypatch.setattr(cases_module, "patiently", sometimes_held)
    assert store.set_meta("vaka-1", {"patient": "P 1"})["patient"] == "P 1"
    store.delete("vaka-1")
    assert store.all() == [] and held["replace"] and held["rename"]


# ---- starting ----------------------------------------------------------------------------------
def test_a_port_that_is_taken_is_passed_over(monkeypatch):
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        taken = other.getsockname()[1]
        monkeypatch.setattr(launcher, "running_version", lambda url: None)      # it answers, but it is another program
        assert launcher.find_port(taken) == (None, None)                        # asked for by number: no other is chosen
        monkeypatch.setattr(launcher, "PORTS", [taken, 0])
        assert launcher.find_port(None) == (0, None)
        monkeypatch.setattr(launcher, "running_version", lambda url: "3.1.0")
        assert launcher.find_port(None) == (taken, "3.1.0")


def test_a_reserved_port_is_not_free(monkeypatch):
    """Windows keeps ranges of ports for itself (WinError 10013): nobody answers there, yet it cannot be used."""
    class Reserved(socket.socket):
        def bind(self, address):
            raise PermissionError(10013, "reserved")

    monkeypatch.setattr(launcher.socket, "socket", Reserved)
    assert not launcher.can_listen(8000)


def test_a_library_that_cannot_be_loaded_is_explained(tmp_path, monkeypatch, capsys):
    """torch without the Visual C++ files: OSError [WinError 126], not ModuleNotFoundError."""
    class Broken:
        def find_spec(self, name, path=None, target=None):
            if name == "uvicorn":
                raise OSError("[WinError 126] c10.dll")

    monkeypatch.setattr(launcher, "CASES_DIR", tmp_path / "cases")
    monkeypatch.setattr(launcher, "find_port", lambda wanted: (8000, None))
    monkeypatch.setattr(sys, "argv", ["backend", "--no-browser"])
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.delitem(sys.modules, "uvicorn", raising=False)
    monkeypatch.setattr(sys, "meta_path", [Broken(), *sys.meta_path])
    assert launcher.main() == 1
    said = capsys.readouterr().out
    assert "c10.dll" in said and launcher.VC_REDIST in said


@pytest.mark.parametrize("folder, service", [
    ("OneDrive/Masaustu/NeuraScan", "OneDrive"), ("OneDrive - Hastane/x", "OneDrive"), ("Dropbox/x", "Dropbox"),
    ("Google Drive/x", "Google Drive"), ("NeuraScan", None),
])
def test_a_folder_that_is_copied_to_a_cloud_is_noticed(tmp_path, monkeypatch, folder, service):
    for name in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial"):
        monkeypatch.delenv(name, raising=False)
    assert cloud_service(tmp_path / folder) == service
    monkeypatch.setenv("OneDrive", str(tmp_path))           # wherever Windows says it is
    assert cloud_service(tmp_path / folder) in ("OneDrive", service)
    assert cloud_service(tmp_path / "Belgeler") == "OneDrive"


def _launch(folder, *args):
    command = ["cmd", "/c", str(folder / "NeuraScan-Baslat.bat"), *args] if os.name == "nt" else \
        ["bash", str(folder / "baslat.sh"), *args]
    return subprocess.run(command, capture_output=True, stdin=subprocess.DEVNULL, timeout=300, encoding="utf-8",
                          errors="replace")


def test_the_start_script_really_runs(tmp_path):
    """The script of this system, in a folder with spaces and Turkish letters: first start, second start, moved away.

    The program itself is a stand-in and there is nothing to download, so this needs no internet.
    """
    folder = tmp_path / "Masaüstü (yeni) ığş"
    (folder / "backend").mkdir(parents=True)
    for name in ("NeuraScan-Baslat.bat", "baslat.sh"):
        shutil.copy(ROOT / name, folder / name)
    (folder / "requirements.txt").write_text("# nothing\n")
    (folder / "backend" / "__main__.py").write_text("import sys; print('OPENED', sys.version_info[:2], sys.argv[1:])\n")

    first = _launch(folder, "--port", "8123")
    assert first.returncode == 0 and "OPENED (3, 1" in first.stdout and "'8123'" in first.stdout, first.stdout + first.stderr
    assert "Paketler" in first.stdout and (folder / ".venv" / "kurulu-requirements.txt").is_file()

    second = _launch(folder)
    assert second.returncode == 0 and "OPENED" in second.stdout and "Paketler" not in second.stdout, second.stdout

    # An environment that was installed once and works is kept, whatever its Python version: making it again would
    # need the internet and perhaps another Python. Only one whose installation never finished is made again.
    for name in ("NeuraScan-Baslat.bat", "baslat.sh"):
        text = (folder / name).read_bytes()
        assert text.count(b"3\\.1[123]") == 1
        (folder / name).write_bytes(text.replace(b"3\\.1[123]", b"3\\.9[789]"))      # now this Python is unsupported
    kept = _launch(folder)
    assert kept.returncode == 0 and "OPENED" in kept.stdout and "Sanal ortam" not in kept.stdout, kept.stdout
    (folder / ".venv" / "kurulu-requirements.txt").unlink()
    assert "Sanal ortam" in _launch(folder).stdout

    (folder / "backend" / "__main__.py").write_text("import sys; sys.exit(3)\n")
    assert _launch(folder).returncode != 0


@pytest.mark.skipif(os.name != "nt", reason="opening a file inside a ZIP starts it alone only on Windows")
def test_the_windows_launcher_alone_asks_to_unpack_first(tmp_path):
    shutil.copy(ROOT / "NeuraScan-Baslat.bat", tmp_path)
    result = _launch(tmp_path)
    assert result.returncode == 1 and "ayikla" in result.stdout and "Sanal ortam" not in result.stdout


@pytest.mark.parametrize("script", ["NeuraScan-Baslat.bat", "baslat.sh"])
def test_the_start_scripts_take_only_versions_with_ready_made_packages(script):
    text = (ROOT / script).read_text(encoding="utf-8")
    assert "(3, 11) <= sys.version_info[:2] <= (3, 13)" in text and "3\\.1[123]" in text
