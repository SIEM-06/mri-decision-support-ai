"""The Kaggle notebooks run from top to bottom, unattended, on fake patients on this computer."""

import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("monai")

from src.brats.data import find_cases, load_split, save_split  # noqa: E402
from src.brats.evaluate import evaluate, file_sha256  # noqa: E402
from src.brats.model import load_checkpoint, save_checkpoint  # noqa: E402
from src.brats.synthetic import make_synthetic_ucsf  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _code(name: str) -> str:
    book = json.loads((ROOT / "notebooks" / name).read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in book["cells"] if c["cell_type"] == "code"]
    assert not any(line.startswith(("!", "%")) for cell in cells for line in cell.splitlines()), "plain Python only"
    return "\n\n".join(cells)


def _run(name, tmp_path, inputs, working, repo, **extra):
    script = tmp_path / f"{Path(name).stem}.py"
    script.write_text(_code(name), encoding="utf-8")
    env = {**os.environ, "NEURASCAN_INPUT": str(inputs), "NEURASCAN_WORKING": str(working), "NEURASCAN_REPO": str(repo),
           "MPLBACKEND": "Agg", "OMP_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": "", **extra}
    working.mkdir(exist_ok=True)
    done = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True, timeout=900, cwd=tmp_path)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    return done.stdout


@pytest.fixture(scope="module")
def fake_repo(fake_brats_dir, tiny_checkpoint, tmp_path_factory):
    """The repo as the notebooks see it, with published results that belong to the fake patients."""
    repo = tmp_path_factory.mktemp("repo")
    (repo / "src").symlink_to(ROOT / "src")
    results = repo / "results/segresnet_brats2020"
    ids = [c["case_id"] for c in find_cases(fake_brats_dir)]
    save_split({"train": ids[:4], "val": ids[4:6], "test": ids[6:]}, results / "split.json")
    evaluate(fake_brats_dir, tiny_checkpoint, results / "split.json", results, num_workers=0)
    (results / "model.json").write_text(json.dumps({"sha256": file_sha256(tiny_checkpoint)}))
    return repo


def test_training_notebook_in_two_sessions(fake_brats_dir, tiny_checkpoint, fake_repo, tmp_path):
    inputs = tmp_path / "input"
    small = "--roi 16 16 16 --init-filters 8 --epochs 7 --num-workers 0"
    # Path.rglob does not follow links to folders, so the data is linked file by file.
    for case in find_cases(fake_brats_dir):
        for path in (*case["image"], case["label"]):
            target = inputs / "brats" / case["case_id"] / Path(path).name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(path)

    first = tmp_path / "session1"
    log = _run("kaggle_egitim_v3.ipynb", tmp_path, inputs, first, fake_repo,
               NEURASCAN_TRAIN_ARGS=small + " --max-hours 0.0000001")
    assert "Önceki oturum yok" in log and "DEVAM GEREKİYOR" in log and "BİTTİ" not in log
    assert (first / "segresnet_v3/last_model.pt").is_file() and not (first / "cache").exists()
    assert not list((first / "segresnet_v3/eval").iterdir())              # nothing is measured before training ends

    # Second session: the first one's output and the old model are attached as inputs.
    first.rename(inputs / "onceki")
    (inputs / "eski").mkdir()
    (inputs / "eski/best_model.pt").write_bytes(tiny_checkpoint.read_bytes())
    second = tmp_path / "session2"
    log = _run("kaggle_egitim_v3.ipynb", tmp_path, inputs, second, fake_repo, NEURASCAN_TRAIN_ARGS=small)
    assert "Önceki oturum bulundu" in log and "Resumed from epoch 1" in log and "Planned: 7 epochs" in log
    assert log.rstrip().endswith("BİTTİ. Output sekmesinden neurascan_v3_sonuc.zip dosyasını indir."), log[-2000:]

    with zipfile.ZipFile(second / "neurascan_v3_sonuc.zip") as zf:
        names = set(zf.namelist())
        assert {"best_model.pt", "history.json", "split.json", "MODEL_KARTI.md", "postprocess_val.json",
                "eval/model.json", "eval/test_summary.json", "eval/test_per_case.csv", "eval/test_paired.json",
                "eval/test_missing_table.json", "eval/val_summary.json", "eval/v2/test_per_case.csv"} <= names
        assert "last_model.pt" not in names and not any(n.endswith((".nii", ".nii.gz", ".npy")) for n in names)
        paired = json.loads(zf.read("eval/test_paired.json"))
        info = json.loads(zf.read("eval/model.json"))
        summary = json.loads(zf.read("eval/test_summary.json"))
        split = json.loads(zf.read("split.json"))
    assert split == load_split(fake_repo / "results/segresnet_brats2020/split.json")
    assert paired["num_cases"] == 2 and paired["abs_volume_error_cm3"] is not None
    # Scores, file and postprocessing limits all belong to the same weights.
    best = second / "segresnet_v3/best_model.pt"
    assert info["sha256"] == summary["checkpoint_sha256"] == file_sha256(best)
    assert "postprocess" in torch.load(best, weights_only=True)["config"]


def test_external_notebook_runs_and_continues(tiny_checkpoint, fake_repo, tmp_path):
    inputs, working = tmp_path / "input", tmp_path / "working"
    make_synthetic_ucsf(inputs / "ucsf", num_cases=4)
    (inputs / "eski").mkdir()
    (inputs / "eski/best_model.pt").write_bytes(tiny_checkpoint.read_bytes())
    model, ckpt = load_checkpoint(tiny_checkpoint)
    config = {**ckpt["config"], "supports_missing": True}
    save_checkpoint(inputs / "yarim/best_model.pt", model, config)         # best epoch so far of an unfinished training
    with pytest.raises(AssertionError, match="Eğitimi bitmiş tam bir yeni model gerekli"):
        _run("kaggle_dis_dogrulama.ipynb", tmp_path, inputs, working, fake_repo)
    finished = {**config, "postprocess": {"min_component_voxels": 0, "et_min_voxels": 0}}
    save_checkpoint(inputs / "yeni/best_model.pt", model, finished)

    log = _run("kaggle_dis_dogrulama.ipynb", tmp_path, inputs, working, fake_repo)
    assert "Eğitimi bitmemiş model, kullanılmadı" in log
    assert "BİTTİ" in log and "ANA GRUP" in log and "YARIM SONUÇ" not in log.split("--- v3")[-1]
    with zipfile.ZipFile(working / "neurascan_dis_dogrulama.zip") as zf:
        names = set(zf.namelist())
        assert {"v3/external_summary.json", "v3/external_per_case.csv", "v2/external_summary.json", "ana_grup_paired.json"} <= names
        assert all(n.endswith((".json", ".csv")) for n in names)
        # The same weights under two names: no difference, on the two patients of the primary group.
        paired = json.loads(zf.read("ana_grup_paired.json"))
        assert paired["num_cases"] == 2 and paired["dice"]["mean"]["mean_difference"] == 0

    # A later session starts from this output and measures nobody again.
    working.rename(inputs / "onceki")
    log = _run("kaggle_dis_dogrulama.ipynb", tmp_path, inputs, tmp_path / "again", fake_repo)
    assert "Önceki sonuçlar alındı: v3 4 hasta" in log and "BİTTİ" in log
    assert "] Dice TC" not in log                     # the line written for each measured patient


def test_external_notebook_downloads_only_the_primary_group(tmp_path):
    """Patients with a BraTS 2021 id are never fetched, and a damaged file is refused."""
    import hashlib

    cell = next(c for c in _code("kaggle_dis_dogrulama.ipynb").split("\n\nimport csv\nimport hashlib")[1:])
    scope = {"json": json, "Path": Path, "time": None}
    exec("import csv\nimport hashlib" + cell.split("\nDATA = INPUT")[0], scope)

    def entry(patient, digest):
        return {"rfilename": f"{patient}/{patient}_T1.nii.gz", "lfs": {"sha256": digest}}

    good = hashlib.sha256(b"scan").hexdigest()
    listing = [entry("UCSF-PDGM-0004", good), entry("UCSF-PDGM-0005", good), {"rfilename": "README.md"}]
    asked = []

    def fetch(url):
        asked.append(url)
        if "/api/" in url:
            return json.dumps({"siblings": listing}).encode()
        return b"ID,BraTS21 ID\nUCSF-PDGM-004,\nUCSF-PDGM-005,BraTS2021_00001\n" if url.endswith(".csv") else b"scan"

    scope["fetch"] = fetch
    scope["download_ucsf"](tmp_path / "a")
    assert (tmp_path / "a/UCSF-PDGM-0004/UCSF-PDGM-0004_T1.nii.gz").read_bytes() == b"scan"
    assert not any("0005" in url for url in asked) and all(scope["UCSF_REVISION"] in url for url in asked)

    listing[0] = entry("UCSF-PDGM-0004", "0" * 64)
    with pytest.raises(AssertionError, match="Bozuk dosya"):
        scope["download_ucsf"](tmp_path / "b")


def test_version_4_training_notebook_in_two_sessions(fake_brats_dir, tmp_path):
    """Trains with repeated patients, resumes, picks the limits on validation patients and never opens a test patient."""
    repo, inputs = tmp_path / "repo", tmp_path / "input"
    (repo / "results/v4_veri").mkdir(parents=True)
    (repo / "src").symlink_to(ROOT / "src")
    cases = find_cases(fake_brats_dir)
    ids = [c["case_id"] for c in cases]
    save_split({"train": ids[:4], "val": ids[4:6], "test": ids[6:]}, repo / "results/v4_veri/split.json")
    (repo / "results/v4_veri/repeat.json").write_text(json.dumps({ids[0]: 3}))
    for case in cases:                          # images and masks come from two different inputs, as on Kaggle
        for path in (*case["image"], case["label"]):
            target = inputs / ("maske" if path == case["label"] else "goruntu") / case["case_id"] / Path(path).name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(path)
    small = "--roi 16 16 16 --init-filters 8 --epochs 7 --num-workers 0"
    log = _run("kaggle_egitim_v4.ipynb", tmp_path, inputs, tmp_path / "bir", repo, NEURASCAN_TRAIN_ARGS=small + " --max-hours 0.0000001")
    assert "Repeated patients: 6 patches per epoch" in log and "DEVAM GEREKİYOR" in log
    (tmp_path / "bir").rename(inputs / "onceki")
    shutil.rmtree(inputs / "onceki/data")       # on Kaggle the links are outside the output
    log = _run("kaggle_egitim_v4.ipynb", tmp_path, inputs, tmp_path / "iki", repo, NEURASCAN_TRAIN_ARGS=small)
    assert "Önceki oturum bulundu" in log and "Resumed from epoch 1" in log and "BİTTİ" in log
    out = tmp_path / "iki/segresnet_v4"
    assert (out / "postprocess_val.json").is_file() and not list(out.rglob("*test*"))


def test_version_4_is_measured_once_and_judged_by_the_fixed_rule(fake_brats_dir, tiny_checkpoint, tmp_path):
    repo, inputs = tmp_path / "repo", tmp_path / "input"
    (repo / "results/v4_veri").mkdir(parents=True)
    (repo / "src").symlink_to(ROOT / "src")
    cases, test = find_cases(fake_brats_dir)[:4], []
    for n, case in enumerate(cases):            # two patients under BraTS 2023 names, two under the older ones
        name = f"BraTS-GLI-{n:05d}-000" if n < 2 else f"BT{n:04d}"
        kinds = ("-t2f", "-t1n", "-t1c", "-t2w", "-seg") if n < 2 else ("_flair", "_t1", "_t1ce", "_t2", "_seg")
        (inputs / "set" / name).mkdir(parents=True)
        for path, kind in zip((*case["image"], case["label"]), kinds):
            shutil.copy(path, inputs / "set" / name / f"{name}{kind}.nii.gz")
        test.append(name)
    save_split({"train": ["x"], "val": ["y"], "test": test}, repo / "results/v4_veri/split.json")
    make_synthetic_ucsf(inputs / "ucsf", num_cases=8)
    table = inputs / "ucsf/UCSF-PDGM-metadata.csv"
    head, *rows = table.read_text().splitlines()
    table.write_text("\n".join([head + ",WHO CNS Grade", *(f"{r},{2 + n % 4}" for n, r in enumerate(rows))]) + "\n")

    (inputs / "v3").mkdir()
    (inputs / "v3/best_model.pt").write_bytes(tiny_checkpoint.read_bytes())
    old = repo / "results/segresnet_v3/external_ucsf_pdgm"
    subprocess.run([sys.executable, "-m", "src.brats.external", "--data-dir", str(inputs / "ucsf"), "--metadata", str(table),
                    "--checkpoint", str(tiny_checkpoint), "--out-dir", str(old)], check=True, cwd=ROOT, capture_output=True)
    model, ckpt = load_checkpoint(tiny_checkpoint)
    config = {**ckpt["config"], "recipe": {"repeated": True}}
    save_checkpoint(inputs / "v4/best_model.pt", model, config)
    sha = {"NEURASCAN_V3_SHA": file_sha256(tiny_checkpoint)[:8]}
    with pytest.raises(AssertionError, match="bitmiş bir v4 gerekli"):
        _run("kaggle_v4_test.ipynb", tmp_path, inputs, tmp_path / "w", repo, **sha)
    save_checkpoint(inputs / "v4/best_model.pt", model, {**config, "postprocess": {"min_component_voxels": 0, "et_min_voxels": 0}})
    log = _run("kaggle_v4_test.ipynb", tmp_path, inputs, tmp_path / "w", repo, **sha)
    assert "BİTTİ." in log, log[-3000:]
    with zipfile.ZipFile(tmp_path / "w/neurascan_v4_test.zip") as zf:
        result = json.loads(zf.read("karar.json"))
        assert "ucsf/v4/external_per_case.csv" in zf.namelist()
    # The same weights twice: no gain, so the main condition must fail.
    assert result["ships"] is False and result["conditions"]["1_ucsf_grade_2_3_ET"]["mean"] == 0
    assert result["conditions"]["4_own_test_common"]["n"] == 2 and result["utsw_test"]["ET"]["n"] == 2
