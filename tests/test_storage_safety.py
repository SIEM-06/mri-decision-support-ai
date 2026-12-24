"""What must survive crashes and second copies: a correction's mask with its numbers, a running analysis, the grid."""

import http.server
import json
import os
import shutil
import subprocess
import sys
import textwrap
import threading
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("fastapi")
nib = pytest.importorskip("nibabel")

import backend  # noqa: E402
import backend.cases as cases_module  # noqa: E402
from backend import __main__ as launcher  # noqa: E402
from backend.cases import CaseStore, measure, new_case  # noqa: E402
from backend.effective import corrected_mask_file  # noqa: E402
from backend.folder_lock import FolderInUse, lock_folder  # noqa: E402
from backend.scans import Scan, ScanError, onto_grid, same_grid  # noqa: E402
from src.brats.data import MODALITIES  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SHAPE = (40, 30, 20)
AFFINE = np.diag([-1.0, -2.0, 3.0, 1.0])        # LPS; one voxel is 6 mm³


def _labels(size):
    labels = np.zeros(SHAPE, np.uint8)
    labels[4:4 + size, 5:9, 6:10] = 2
    return labels


def _finished_case(cases_dir, case_id="vaka-1", affine=AFFINE, labels=None, brain=slice(2, -2)):
    """A finished case on disk, as the program itself would have stored it, without running a model."""
    folder = cases_dir / case_id
    folder.mkdir(parents=True)
    scan = np.zeros(SHAPE, np.float32)
    scan[brain, 2:-2, 1:-1] = 300
    for name in MODALITIES:
        nib.save(nib.Nifti1Image(scan, affine), folder / f"{name}.nii.gz")
    labels = _labels(8) if labels is None else labels
    nib.save(nib.Nifti1Image(labels, affine), folder / "seg.nii.gz")
    analysis, summary = measure(labels, affine, folder / "flair.nii.gz")
    case = new_case(case_id, "Vaka", SHAPE, status="done", analysis=analysis, summary=summary)
    (folder / "case.json").write_text(json.dumps(case), encoding="utf-8")
    return folder


def _correct(store, tmp_path, labels, case_id="vaka-1", affine=AFFINE):
    drawing = tmp_path / "drawing.nii.gz"
    nib.save(nib.Nifti1Image(labels, affine), drawing)
    return store.save_correction(case_id, drawing)


def _masks(folder):
    return sorted(p.name for p in folder.glob("*seg_corrected*"))


# ---- a correction's mask and its numbers belong together ----------------------------------------
class PowerCut(BaseException):
    """Stops everything, like a crash: no except-Exception clean-up runs."""


@pytest.fixture
def store(tmp_path):
    _finished_case(tmp_path / "cases")
    return CaseStore(tmp_path / "cases", tmp_path / "models")


@pytest.mark.parametrize("first", [None, 5])
def test_a_crash_between_mask_and_numbers_keeps_the_old_pair(store, tmp_path, monkeypatch, first):
    folder = tmp_path / "cases" / "vaka-1"
    if first:
        _correct(store, tmp_path, _labels(first))
    before = store.get("vaka-1")["correction"]

    def cut(self, case):
        raise PowerCut

    with monkeypatch.context() as patch:
        patch.setattr(CaseStore, "_write_json", cut)
        patch.setattr(CaseStore, "_drop_unused_masks", lambda *args: None)      # a dead process tidies nothing
        with pytest.raises(PowerCut):
            _correct(store, tmp_path, _labels(2))

    case = CaseStore(tmp_path / "cases", tmp_path / "models").get("vaka-1")      # next start
    assert case["correction"] == before
    if first:
        stored = np.asarray(nib.load(folder / corrected_mask_file(case)).dataobj)
        assert np.array_equal(stored, _labels(first))
        assert case["correction"]["analysis"]["volumes_cm3"]["WT"] == pytest.approx(np.count_nonzero(stored) * 0.006)
    assert len(_masks(folder)) == (1 if first else 0)               # the half-saved one is gone


def test_each_revision_has_its_own_file_and_only_the_current_one_is_kept(store, tmp_path):
    folder = tmp_path / "cases" / "vaka-1"
    for revision, size in ((1, 5), (2, 6)):
        case = _correct(store, tmp_path, _labels(size))
        assert case["correction"]["revision"] == revision
        assert _masks(folder) == [corrected_mask_file(case)] == [f"seg_corrected-{revision}.nii.gz"]
    store.delete_correction("vaka-1")
    assert _masks(folder) == []


def test_corrections_saved_by_the_previous_version_stay_readable(store, tmp_path):
    from fastapi.testclient import TestClient

    from backend.app import create_app

    folder = tmp_path / "cases" / "vaka-1"
    _correct(store, tmp_path, _labels(5))
    case = json.loads((folder / "case.json").read_text(encoding="utf-8"))
    del case["correction"]["file"]                                  # as saved before files had numbers
    (folder / "case.json").write_text(json.dumps(case), encoding="utf-8")
    (folder / "seg_corrected-1.nii.gz").rename(folder / "seg_corrected.nii.gz")

    client = TestClient(create_app(cases_dir=tmp_path / "cases", models_dir=tmp_path / "models"))
    response = client.get("/api/cases/vaka-1/volumes/seg_corrected.nii.gz")
    assert response.status_code == 200
    assert response.content == (folder / "seg_corrected.nii.gz").read_bytes()
    assert client.get("/api/cases/vaka-1/report.pdf").status_code == 200
    (tmp_path / "d.nii.gz").write_bytes(response.content)
    again = client.put("/api/cases/vaka-1/correction", content=(tmp_path / "d.nii.gz").read_bytes()).json()
    assert again["correction"]["revision"] == 2 and _masks(folder) == ["seg_corrected-2.nii.gz"]


def test_a_mask_name_in_case_json_cannot_lead_out_of_the_folder():
    for name in ("../../x.nii.gz", "seg.nii.gz", "/etc/passwd", 7):
        assert corrected_mask_file({"correction": {"file": name}}) == "seg_corrected.nii.gz"


# ---- one program per case folder -------------------------------------------------------------------
_HOLDER = """
import sys
from backend.folder_lock import lock_folder
lock_folder(sys.argv[1], port=8123)
print("locked", flush=True)
sys.stdin.read()
"""


@pytest.fixture
def other_copy(tmp_path):
    """Another process that has the case folder open."""
    holder = subprocess.Popen([sys.executable, "-c", _HOLDER, str(tmp_path / "cases")], cwd=ROOT,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    assert holder.stdout.readline().strip() == "locked"
    yield holder
    holder.kill()
    holder.wait(20)


def test_a_second_copy_does_not_touch_the_running_analysis(tmp_path, other_copy):
    folder = _finished_case(tmp_path / "cases")
    case = json.loads((folder / "case.json").read_text(encoding="utf-8")) | {"status": "running"}
    (folder / "case.json").write_text(json.dumps(case), encoding="utf-8")

    with pytest.raises(FolderInUse) as caught:
        CaseStore(tmp_path / "cases", tmp_path / "models")
    assert caught.value.port == 8123
    assert json.loads((folder / "case.json").read_text(encoding="utf-8"))["status"] == "running"

    other_copy.kill()                               # a crash releases the lock: no clean-up was possible
    other_copy.wait(20)
    store = CaseStore(tmp_path / "cases", tmp_path / "models")
    assert store.get("vaka-1")["status"] == "failed"
    lock_folder(tmp_path / "cases")                 # the same process may ask again


def test_the_second_start_explains_itself(tmp_path, other_copy, monkeypatch, capsys):
    opened = []
    monkeypatch.setattr(launcher, "CASES_DIR", tmp_path / "cases")
    monkeypatch.setattr(launcher.webbrowser, "open", opened.append)
    monkeypatch.setattr(launcher, "port_in_use", lambda port: False)

    monkeypatch.setattr(sys, "argv", ["backend", "--port", "8001"])
    assert launcher.main() == 1
    text = capsys.readouterr().out
    assert "zaten açık" in text and "http://127.0.0.1:8123" in text and opened == []

    # Same port: the first copy is still loading, so wait for it and show it.
    answers = iter([False, False, True])
    monkeypatch.setattr(launcher, "port_in_use", lambda port: next(answers))
    monkeypatch.setattr(launcher.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(sys, "argv", ["backend", "--port", "8123"])
    assert launcher.main() == 0
    assert opened == ["http://127.0.0.1:8123"]


# ---- the same grid, judged in millimetres ------------------------------------------------------------
def _grid(spacing=1.0, shift=0.0):
    affine = np.diag([-spacing, -1.0, 1.0, 1.0])
    affine[0, 3] = shift
    return affine


@pytest.mark.parametrize("other, expected", [
    (_grid(1.009), False),                      # 2 mm off at the far end of 240 voxels
    (_grid(1.0002), True),                       # 0.05 mm off at the far end
    (_grid(shift=0.05), True),
    (_grid(shift=0.2), False),
])
def test_grids_are_compared_at_their_corners(other, expected):
    shape = (240, 240, 155)
    assert same_grid(other, _grid(), shape) is expected and same_grid(_grid(), other, shape) is expected
    small = Scan(np.zeros((240, 4, 4), np.uint8), other)
    if expected:
        assert onto_grid(small, small.data.shape, _grid()).shape == small.data.shape
    else:
        with pytest.raises(ScanError):
            onto_grid(small, small.data.shape, _grid())


def test_the_tolerance_shrinks_with_the_voxels():
    fine, moved = np.diag([0.1, 0.1, 0.1, 1.0]), np.diag([0.1, 0.1, 0.1, 1.0])
    moved[0, 3] = 0.05                           # half a voxel
    assert not same_grid(fine, moved, (64, 64, 64))


# ---- the launch scripts ---------------------------------------------------------------------------------
@pytest.mark.skipif(os.name == "nt", reason="baslat.sh is for Linux and macOS")
@pytest.mark.parametrize("pip_works", [True, False])
def test_a_half_made_environment_is_made_again(tmp_path, pip_works):
    shutil.copy(ROOT / "baslat.sh", tmp_path / "baslat.sh")
    (tmp_path / "requirements.txt").write_text("x\n")
    log = tmp_path / "log"

    def program(path, body):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/usr/bin/env bash\n" + textwrap.dedent(body))
        path.chmod(0o755)

    # What an interrupted "python -m venv" leaves: a python without pip.
    program(tmp_path / ".venv/bin/python", f'echo "old $*" >> "{log}"\n'
            + ("" if pip_works else '[[ "$*" == *pip* ]] && exit 1\n') + "exit 0")
    program(tmp_path / "bin/python3.13", f'''
        echo "base $*" >> "{log}"
        if [[ "$*" == *venv* ]]; then
            printf '#!/usr/bin/env bash\\necho "new $*" >> "{log}"\\n' > .venv/bin/python
        fi
        ''')
    result = subprocess.run(["bash", str(tmp_path / "baslat.sh"), "--no-browser"], capture_output=True, encoding="utf-8",
                            env=os.environ | {"PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}"})
    assert result.returncode == 0, result.stderr
    lines = log.read_text().splitlines()
    if pip_works:
        assert not any("venv" in line for line in lines) and lines[-1] == "old -m backend --no-browser"
    else:
        assert "base -m venv --clear .venv" in lines and lines[-1] == "new -m backend --no-browser"


@pytest.mark.skipif(os.name == "nt", reason="baslat.sh is for Linux and macOS")
@pytest.mark.parametrize("pip_install", ["works", "fails"])
def test_an_environment_that_is_busy_for_a_moment_is_kept(tmp_path, pip_install):
    """Update from version 2: the environment is complete but older, and its python cannot be started the first time.

    That happens when another program holds the file ("text file busy", on Windows a virus scan). One failure used to
    delete the working environment, after which the program needed the internet just to start.
    """
    shutil.copy(ROOT / "baslat.sh", tmp_path / "baslat.sh")
    (tmp_path / "requirements.txt").write_text("new\n")
    python = tmp_path / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    (tmp_path / ".venv/kurulu-requirements.txt").write_text("old\n")
    python.write_text(f'''#!/usr/bin/env bash
echo "$*" >> "{tmp_path}/log"
[ "$(wc -l < "{tmp_path}/log")" = 1 ] && exit 126
[[ "$*" == *install* && {pip_install} == fails ]] && exit 1
exit 0
''')
    python.chmod(0o755)
    result = subprocess.run(["bash", str(tmp_path / "baslat.sh")], capture_output=True, encoding="utf-8")
    lines, marker = (tmp_path / "log").read_text().splitlines(), (tmp_path / ".venv/kurulu-requirements.txt").read_text()
    assert python.is_file() and "install" in lines[2]
    if pip_install == "works":
        assert result.returncode == 0 and lines[-1] == "-m backend" and marker == "new\n"
    else:       # said clearly, not started with missing packages, and tried again next time
        assert result.returncode == 1 and "İnternet" in result.stderr
        assert not any("backend" in line for line in lines) and marker == "old\n"


def test_started_by_hand_with_the_packages_of_the_old_version(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(launcher, "CASES_DIR", tmp_path / "cases")
    monkeypatch.setattr(launcher, "port_in_use", lambda port: False)
    monkeypatch.setattr(sys, "argv", ["backend", "--no-browser"])
    monkeypatch.setitem(sys.modules, "uvicorn", None)
    assert launcher.main() == 1
    said = capsys.readouterr().out
    assert "uvicorn" in said and "requirements.txt" in said


@pytest.mark.parametrize("answer, code, said", [
    ({"available": True}, 1, "eski"),                                  # version 2 did not say its version
    ({"available": True, "app_version": "9.9.9"}, 1, "9.9.9"),
    ({"available": True, "app_version": backend.__version__}, 0, "zaten çalışıyor"),
    (["something else"], 1, "başka bir program"),
])
def test_an_open_copy_of_another_version_is_not_shown_as_this_one(monkeypatch, capsys, answer, code, said):
    """Its old server code would answer, while the page files on the disk are already new."""
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(answer).encode())

        def log_message(self, *_):
            pass

    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        monkeypatch.setattr(sys, "argv", ["backend", "--no-browser", "--port", str(server.server_port)])
        assert launcher.main() == code
        server.shutdown()
    assert said in capsys.readouterr().out


def test_the_windows_launcher_notices_every_failure():
    raw = (ROOT / "NeuraScan-Baslat.bat").read_bytes()
    text = raw.decode("ascii")
    # "if errorlevel 1" means >= 1, but a crashed program ends with a negative code (0xC0000005 = -1073741819).
    assert "if errorlevel" not in text and "if not errorlevel" not in text
    assert "-m pip --version" in text and "-m venv --clear .venv" in text
    # A python folder copied together with the program is used when none is installed, but only to make the .venv: so
    # the packages are always compared with requirements.txt, also after an update.
    assert 'if exist "python\\python.exe" set "FOUND=python\\python.exe"' in text
    assert text.count("-m backend") == 1 and '"%PY%" -m backend' in text
    labels = {line[1:].strip() for line in text.splitlines() if line.startswith(":")}
    assert {line.split("goto ")[1].strip() for line in text.splitlines() if "goto " in line} <= labels
