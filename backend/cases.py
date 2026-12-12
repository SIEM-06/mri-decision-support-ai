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
from datetime import date, datetime
from pathlib import Path

import nibabel as nib
import numpy as np

from backend.model_info import describe_model, find_model
from backend.quality import quality_warnings, sequence_facts
from src.brats.analysis import analyze_segmentation, summary_sentence
from src.brats.data import MODALITIES
from src.brats.predict import predict_case

VOLUME_NAMES = (*MODALITIES, "seg")
VERDICTS = ("ok", "partial", "wrong")
_ID_PATTERN = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
_LABELS = {"flair": "FLAIR", "t1": "T1", "t1ce": "T1ce", "t2": "T2"}
_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")
PATIENT_MAX = 80

# Keys added after the first release. Old case.json files lack them; reading fills these in.
_DEFAULTS = {"patient": None, "study_date": None, "warnings": []}


class CaseError(ValueError):
    """A problem with the user's input; the message is shown to them."""


class CaseBusy(RuntimeError):
    """The case is being analysed right now, so it cannot be deleted."""


def clean_patient(value: str | None) -> str | None:
    """Free-text patient label: trimmed, empty -> None."""
    value = (value or "").strip()
    if len(value) > PATIENT_MAX:
        raise CaseError(f"Hasta etiketi en fazla {PATIENT_MAX} karakter olabilir.")
    return value or None


def clean_study_date(value: str | None) -> str | None:
    """Study date as YYYY-MM-DD (what <input type="date"> sends), empty -> None."""
    value = (value or "").strip()
    if not value:
        return None
    try:
        # The pattern first: fromisoformat alone also accepts forms like "20240105".
        if not _DATE_PATTERN.fullmatch(value):
            raise ValueError
        return date.fromisoformat(value).isoformat()
    except ValueError:
        raise CaseError("Çalışma tarihi YYYY-AA-GG biçiminde geçerli bir tarih olmalı.") from None


class CaseStore:
    def __init__(self, cases_dir: Path, models_dir: Path):
        self.cases_dir = Path(cases_dir)
        self.models_dir = Path(models_dir)
        self.cases_dir.mkdir(parents=True, exist_ok=True)
        # One analysis at a time: two 3D inferences in parallel would exhaust memory.
        self._analysis_lock = threading.Lock()
        self._write_lock = threading.Lock()
        # Ids whose analysis is queued or running in this process. A case.json that says
        # "running" after a server restart is stale; only this set says what is really busy.
        self._active: set[str] = set()

    # ---- reading ---------------------------------------------------------
    def case_dir(self, case_id: str) -> Path | None:
        """The case folder, or None. Ids are validated so they can never escape cases_dir."""
        if not _ID_PATTERN.fullmatch(case_id or ""):
            return None
        path = self.cases_dir / case_id
        return path if (path / "case.json").is_file() else None

    def get(self, case_id: str) -> dict | None:
        path = self.case_dir(case_id)
        return self._read(path / "case.json") if path else None

    @staticmethod
    def _read(meta: Path) -> dict:
        case = json.loads(meta.read_text(encoding="utf-8"))
        for key, default in _DEFAULTS.items():
            case.setdefault(key, list(default) if isinstance(default, list) else default)
        return case

    def list(self) -> list[dict]:
        cases = []
        for meta in self.cases_dir.glob("*/case.json"):
            if meta.parent.name.startswith("."):    # an upload or delete in progress
                continue
            case = self._read(meta)
            cases.append({k: case.get(k) for k in ("id", "name", "status", "created_at", "patient", "study_date")})
        return sorted(cases, key=lambda c: c["created_at"], reverse=True)

    def _save_unlocked(self, case: dict) -> None:
        path = self.cases_dir / case["id"] / "case.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(case, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)

    # ---- creating --------------------------------------------------------
    def create(self, name: str, uploads: dict[str, bytes],
               patient: str | None = None, study_date: str | None = None) -> dict:
        """Validate four uploaded scans and store them as a new case (status: queued)."""
        patient, study_date = clean_patient(patient), clean_study_date(study_date)
        case_id = f"{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
        staging = Path(tempfile.mkdtemp(dir=self.cases_dir, prefix=".yukleme-"))
        try:
            shapes, facts = {}, {}
            for modality in MODALITIES:
                label = _LABELS[modality]
                # nibabel decides the format from the file name, so try both spellings.
                image = None
                for suffix in (".nii.gz", ".nii"):
                    raw = staging / f"raw_{modality}{suffix}"
                    raw.write_bytes(uploads[modality])
                    try:
                        image = nib.load(raw)
                        data = np.asanyarray(image.dataobj)  # forces a full read: catches truncated files
                        data_shape = image.shape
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
                facts[modality] = sequence_facts(image, data)
                nib.save(nib.Nifti1Image(data, image.affine, image.header), staging / f"{modality}.nii.gz")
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
                "patient": patient, "study_date": study_date,
                # Unusual input that does not stop the analysis (see backend/quality.py).
                "warnings": quality_warnings(facts),
                "error": None, "analysis": None, "summary": None, "review": None, "model": None,
            }
            (staging / "case.json").write_text(json.dumps(case, ensure_ascii=False), encoding="utf-8")
            staging.rename(self.cases_dir / case_id)
            return case
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise

    # ---- analysing -------------------------------------------------------
    def reserve(self, case_id: str) -> None:
        """Mark a case as busy *before* its analysis thread starts, so it cannot be deleted in between."""
        self._active.add(case_id)

    def analyze(self, case_id: str) -> None:
        """Run the model on a stored case and write the result into case.json.

        Never raises: a failure is recorded on the case so the UI can show it.
        """
        self._active.add(case_id)
        try:
            with self._analysis_lock:
                self._update(case_id, status="running")
                self._update(case_id, **self._run_model(case_id))
        finally:
            self._active.discard(case_id)

    def _run_model(self, case_id: str) -> dict:
        """The fields analysis adds to case.json: measurements on success, the reason on failure."""
        folder = self.cases_dir / case_id
        try:
            model_path = find_model(self.models_dir)
            if model_path is None:
                raise RuntimeError("Model dosyası bulunamadı.")
            predict_case(model_path, [folder / f"{m}.nii.gz" for m in MODALITIES], folder / "seg.nii.gz")

            seg = nib.load(folder / "seg.nii.gz")
            flair = nib.load(folder / "flair.nii.gz")
            analysis = analyze_segmentation(
                np.asarray(seg.dataobj), seg.affine, brain_mask=np.asarray(flair.dataobj) > 0
            )
            return dict(
                status="done", analysis=analysis, summary=summary_sentence(analysis),
                model=describe_model(self.models_dir),
                finished_at=datetime.now().isoformat(timespec="seconds"),
            )
        except Exception as exc:  # noqa: BLE001 - every failure must reach the UI
            return dict(status="failed", error=f"{type(exc).__name__}: {exc}")

    def _update(self, case_id: str, **fields) -> dict:
        """Change some fields of case.json, re-reading it first.

        Re-reading inside the lock matters: the radiologist may edit the patient label
        or save a review while the (slow) analysis runs, and that edit must not be lost.
        """
        with self._write_lock:
            case = self.get(case_id)
            case.update(fields)
            self._save_unlocked(case)
        return case

    # ---- metadata and deleting --------------------------------------------
    def set_meta(self, case_id: str, changes: dict) -> dict:
        """Update patient label and/or study date. Only the keys given are changed."""
        cleaners = {"patient": clean_patient, "study_date": clean_study_date}
        cleaned = {key: cleaners[key](value) for key, value in changes.items() if key in cleaners}
        return self._update(case_id, **cleaned)

    def is_busy(self, case_id: str) -> bool:
        return case_id in self._active

    def delete(self, case_id: str) -> None:
        """Remove a case folder. Refuses while its analysis is queued or running."""
        path = self.case_dir(case_id)
        if path is None:
            raise FileNotFoundError(case_id)
        if self.is_busy(case_id):
            raise CaseBusy(case_id)
        # Belt and braces: the id pattern already forbids "/" and "..", but never follow a
        # symlink out of cases_dir and never delete anything that is not a direct child.
        if path.is_symlink() or path.resolve().parent != self.cases_dir.resolve():
            raise FileNotFoundError(case_id)
        # Rename first (atomic), so a half-deleted folder never shows up as a broken case.
        trash = self.cases_dir / f".silinen-{case_id}"
        path.rename(trash)
        shutil.rmtree(trash, ignore_errors=True)

    # ---- reviewing -------------------------------------------------------
    def set_review(self, case_id: str, verdict: str, note: str) -> dict:
        return self._update(case_id, review={
            "verdict": verdict, "note": note.strip()[:2000],
            "saved_at": datetime.now().isoformat(timespec="seconds"),
        })
