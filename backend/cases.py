"""Case storage and analysis.

A case is a folder: the four scans, the predicted mask, and ``case.json``
holding status, measurements and the radiologist's review.

    data/cases/<case id>/
        flair.nii.gz  t1.nii.gz  t1ce.nii.gz  t2.nii.gz
        seg.nii.gz        (written when analysis finishes)
        case.json
"""

from __future__ import annotations

import json
import re
import shutil
import tempfile
import threading
import uuid
from datetime import datetime
from pathlib import Path

import nibabel as nib
import numpy as np

from backend.model_info import describe_model, find_model
from src.brats.analysis import analyze_segmentation, summary_sentence
from src.brats.data import MODALITIES
from src.brats.predict import predict_case

VOLUME_NAMES = (*MODALITIES, "seg")
VERDICTS = ("ok", "partial", "wrong")
_ID_PATTERN = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
_LABELS = {"flair": "FLAIR", "t1": "T1", "t1ce": "T1ce", "t2": "T2"}


class CaseError(ValueError):
    """A problem with the user's input; the message is shown to them."""


class CaseStore:
    def __init__(self, cases_dir: Path, models_dir: Path):
        self.cases_dir = Path(cases_dir)
        self.models_dir = Path(models_dir)
        self.cases_dir.mkdir(parents=True, exist_ok=True)
        # One analysis at a time: two 3D inferences in parallel would exhaust memory.
        self._analysis_lock = threading.Lock()
        self._write_lock = threading.Lock()

    # ---- reading ---------------------------------------------------------
    def case_dir(self, case_id: str) -> Path | None:
        """The case folder, or None. Ids are validated so they can never escape cases_dir."""
        if not _ID_PATTERN.fullmatch(case_id or ""):
            return None
        path = self.cases_dir / case_id
        return path if (path / "case.json").is_file() else None

    def get(self, case_id: str) -> dict | None:
        path = self.case_dir(case_id)
        return json.loads((path / "case.json").read_text(encoding="utf-8")) if path else None

    def list(self) -> list[dict]:
        cases = []
        for meta in self.cases_dir.glob("*/case.json"):
            case = json.loads(meta.read_text(encoding="utf-8"))
            cases.append({k: case.get(k) for k in ("id", "name", "status", "created_at")})
        return sorted(cases, key=lambda c: c["created_at"], reverse=True)

    def _save(self, case: dict) -> None:
        path = self.cases_dir / case["id"] / "case.json"
        with self._write_lock:
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(case, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(path)

    # ---- creating --------------------------------------------------------
    def create(self, name: str, uploads: dict[str, bytes]) -> dict:
        """Validate four uploaded scans and store them as a new case (status: queued)."""
        case_id = f"{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
        staging = Path(tempfile.mkdtemp(dir=self.cases_dir, prefix=".yukleme-"))
        try:
            shapes = {}
            for modality in MODALITIES:
                label = _LABELS[modality]
                # nibabel decides the format from the file name, so try both spellings.
                image = None
                for suffix in (".nii.gz", ".nii"):
                    raw = staging / f"raw_{modality}{suffix}"
                    raw.write_bytes(uploads[modality])
                    try:
                        image = nib.load(raw)
                        data_shape = image.shape
                        np.asanyarray(image.dataobj)  # forces a full read: catches truncated files
                        break
                    except Exception:
                        image = None
                    finally:
                        if image is None:
                            raw.unlink(missing_ok=True)
                if image is None:
                    raise CaseError(f"{label} dosyası okunamadı. NIfTI (.nii ya da .nii.gz) olmalı.")
                if len(data_shape) != 3:
                    raise CaseError(f"{label} dosyası 3 boyutlu bir hacim değil (boyut: {data_shape}).")
                shapes[modality] = data_shape
                nib.save(nib.Nifti1Image(np.asanyarray(image.dataobj), image.affine, image.header),
                         staging / f"{modality}.nii.gz")
                raw.unlink(missing_ok=True)

            if len(set(shapes.values())) != 1:
                listing = ", ".join(f"{_LABELS[m]} {s}" for m, s in shapes.items())
                raise CaseError(
                    "Dört sekansın boyutları aynı olmalı (aynı hastanın hizalanmış çekimleri). "
                    f"Yüklenen boyutlar: {listing}."
                )

            case = {
                "id": case_id,
                "name": (name or "").strip()[:80] or f"Vaka {case_id[-6:]}",
                "status": "queued",
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "shape": list(shapes["flair"]),
                "error": None, "analysis": None, "summary": None, "review": None, "model": None,
            }
            (staging / "case.json").write_text(json.dumps(case, ensure_ascii=False), encoding="utf-8")
            staging.rename(self.cases_dir / case_id)
            return case
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise

    # ---- analysing -------------------------------------------------------
    def analyze(self, case_id: str) -> None:
        """Run the model on a stored case and write the result into case.json.

        Never raises: a failure is recorded on the case so the UI can show it.
        """
        case = self.get(case_id)
        folder = self.cases_dir / case_id
        with self._analysis_lock:
            try:
                case["status"] = "running"
                self._save(case)

                model_path = find_model(self.models_dir)
                if model_path is None:
                    raise RuntimeError("Model dosyası bulunamadı.")
                predict_case(model_path, [folder / f"{m}.nii.gz" for m in MODALITIES], folder / "seg.nii.gz")

                seg = nib.load(folder / "seg.nii.gz")
                flair = nib.load(folder / "flair.nii.gz")
                analysis = analyze_segmentation(
                    np.asarray(seg.dataobj), seg.affine, brain_mask=np.asarray(flair.dataobj) > 0
                )
                case.update(
                    status="done", analysis=analysis, summary=summary_sentence(analysis),
                    model=describe_model(self.models_dir),
                    finished_at=datetime.now().isoformat(timespec="seconds"),
                )
            except Exception as exc:  # noqa: BLE001 - every failure must reach the UI
                case.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            self._save(case)

    # ---- reviewing -------------------------------------------------------
    def set_review(self, case_id: str, verdict: str, note: str) -> dict:
        case = self.get(case_id)
        case["review"] = {
            "verdict": verdict, "note": note.strip()[:2000],
            "saved_at": datetime.now().isoformat(timespec="seconds"),
        }
        self._save(case)
        return case
