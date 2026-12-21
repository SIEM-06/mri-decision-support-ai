"""Rebuild the bundled sample patient (backend/assets/sample/) from the public scan and the real model.

    python -m backend.make_sample --scans /path/to/BRATS_306

``--scans`` is a folder with flair/t1/t1ce/t2.nii.gz of one Medical Segmentation Decathlon Task01 case (one volume
per sequence). Needs models/best_model.pt and runs it twice (about a minute on a laptop CPU).
Users never need this: the result is part of the repository.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np

from backend.model_info import checkpoint_settings, describe_model, find_model
from backend.provenance import describe_run, git_commit
from backend.sample import ASSETS, follow_up_scans
from backend.scans import Scan, clean_image, read_scan
from src.brats.data import MODALITIES
from src.brats.predict import predict_case

ROOT = Path(__file__).resolve().parent.parent
LPS = nib.orientations.axcodes2ornt("LPS")      # how BraTS stores its files, and what the model was trained on
# Shape of the artificial follow-up; see backend.sample.shrink_lesion. The centre is found below.
DEFORMATION = {"radius": 42.0, "strength": 0.35, "edge": 8.0}


def _to_lps(scan: Scan) -> Scan:
    image = nib.Nifti1Image(scan.data, scan.affine)
    turned = image.as_reoriented(nib.orientations.ornt_transform(nib.io_orientation(scan.affine), LPS))
    return Scan(np.asarray(turned.dataobj).astype(np.int16), turned.affine)


def _save(path: Path, data: np.ndarray, affine: np.ndarray) -> None:
    """Strongest compression: written once, and it keeps the repository small."""
    with nib.openers.ImageOpener(str(path), "wb", compresslevel=9) as f:
        f.write(clean_image(Scan(data, affine)).to_bytes())


def _segment(model: Path, folder: Path, out: Path, settings: dict, sha256: str) -> tuple[np.ndarray, np.ndarray, dict]:
    predict_case(model, [folder / f"{m}.nii.gz" for m in MODALITIES], out)
    image = nib.load(out, mmap=False)
    return np.asarray(image.dataobj), image.affine, describe_run(folder, sha256, settings)


def make_sample(scans_dir: Path, models_dir: Path = ROOT / "models", assets: Path = ASSETS) -> dict:
    assets.mkdir(parents=True, exist_ok=True)
    model_path, model = find_model(models_dir), describe_model(models_dir)
    if model_path is None or model["is_demo"]:
        raise SystemExit("models/best_model.pt gerekli (demo model olmaz).")
    settings = checkpoint_settings(model_path)
    git_commit()        # remembered now, before the files written below make the folder look changed

    for modality in MODALITIES:
        scan = _to_lps(read_scan(scans_dir / f"{modality}.nii.gz", modality))
        _save(assets / f"{modality}.nii.gz", scan.data, scan.affine)
    labels, affine, first = _segment(model_path, assets, assets / "seg_1.nii.gz", settings, model["sha256"])
    _save(assets / "seg_1.nii.gz", labels, affine)

    # The point that is squeezed toward: the middle of the tumour core (labels 1 and 4) in the first study.
    centre = [int(round(c)) for c in np.argwhere((labels == 1) | (labels == 4)).mean(axis=0)]
    info = {
        "source_case": scans_dir.name, "deformation": {"centre": centre, **DEFORMATION},
        "model": {k: model[k] for k in ("available", "is_demo", "name", "epoch", "sha256")}
        | {"test_dice": None, "test_hd95": None, "test_cases": None, "test_stats": None, "test_unverified": False},
        "studies": [{"mask": "seg_1.nii.gz", "provenance": first}],
    }
    target = assets / "sample.json"
    target.write_text(json.dumps(info), encoding="utf-8")       # follow_up_scans reads the deformation from here

    with tempfile.TemporaryDirectory() as tmp:
        scans, affine = follow_up_scans(assets)
        for modality, data in scans.items():
            nib.save(clean_image(Scan(data, affine)), Path(tmp) / f"{modality}.nii.gz")
        labels, affine, second = _segment(model_path, Path(tmp), assets / "seg_2.nii.gz", settings, model["sha256"])
    _save(assets / "seg_2.nii.gz", labels, affine)
    info["studies"].append({"mask": "seg_2.nii.gz", "provenance": second})
    # Lets a test notice if a future scipy version generates a different follow-up than the one that was analysed.
    info["follow_up_sums"] = {m: int(data.sum(dtype=np.int64)) for m, data in scans.items()}
    target.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scans", type=Path, required=True)
    make_sample(parser.parse_args().scans)
    print(f"Örnek hasta yazıldı: {ASSETS}")
