"""Case storage and analysis.

A case is a folder: the four scans, the predicted mask, and ``case.json``
holding status, measurements and the radiologist's review.

    data/cases/<case id>/
        flair.nii.gz  t1.nii.gz  t1ce.nii.gz  t2.nii.gz
        seg.nii.gz              the model's mask; never changed after the analysis
        seg_corrected-<n>.nii.gz    correction n of the radiologist (optional); case.json names the current one
        stability.nii.gz        where mirrored views of the scan disagree (optional)
        degisim-<key>/          change map against an earlier case (optional, see backend/change_maps.py)
        case.json

A sequence that was not acquired has no file (only with a model that supports it). A case made from raw hospital
files starts with nothing but case.json; its images appear when the preparation is done.
"""

from __future__ import annotations

import copy
import errno
import json
import math
import os
import re
import shutil
import tempfile
import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path
from typing import BinaryIO

import nibabel as nib
import numpy as np

from backend.effective import CORRECTED_MASK, corrected_mask_file, measurement_source
from backend.folder_lock import lock_folder
from backend.model_info import checkpoint_settings, describe_model, find_model
from backend.preparation import PreparationFailed, RawScans, prepare_raw, settings as preparation_settings
from backend.provenance import describe_run, sha256_file
from backend.quality import input_problem, orientation_warnings, preparation_warnings, quality_warnings, sequence_facts
from backend.scans import Scan, ScanError, clean_image, copy_limited, onto_grid, read_scan, same_grid
from src.brats.analysis import analyze_segmentation, summary_sentence
from src.brats.data import MODALITIES, REGIONS, brats_labels_to_regions
from src.brats.metrics import dice_per_region
from src.brats.predict import predict_case
from src.patience import patiently
from src.prep.errors import PrepError

VOLUME_NAMES = (*MODALITIES, "seg", "seg_corrected", "stability")
VERDICTS = ("ok", "partial", "wrong")
STAGES = ("queued", "import", "brain", "align", "prepare", "model", "measure")
LABEL_VALUES = (0, 1, 2, 4)
STABILITY_VIEWS = 4
_ID_PATTERN = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
_LABELS = {"flair": "FLAIR", "t1": "T1", "t1ce": "T1ce", "t2": "T2"}
_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")
PATIENT_MAX = 80
# Folders that are being written or deleted. After a crash they are leftovers.
UPLOADING, _DELETING, _PARTIAL = ".yukleme-", ".silinen-", ".yeni-"
IMPORTING = ".ithalat-"         # raw hospital files (backend/imports.py); never survive a restart
CHANGE_FOLDER = "degisim-"      # one change map, inside the later case
CHANGE_RECORD = "kayit.json"

# Keys added after the first release. Old case.json files lack them; reading fills these in.
_DEFAULTS = {
    "patient": None, "study_date": None, "warnings": [], "reviews": [], "provenance": None, "progress": None,
    "correction": None, "stability": None, "sample": False, "sample_note": None,
    "preparation": None,
}
_LIST_KEYS = ("id", "name", "status", "created_at", "patient", "study_date", "sample")

INTERRUPTED = "Analiz yarıda kaldı: program, iş bitmeden kapandı. Yeniden deneyebilirsin."
NOT_PREPARED = ("Görüntüler hazırlanamadan iş durdu ve ham dosyalar gizlilik için silindi. "
                "Dosyaları yeniden yükleyip yeni vaka oluştur, bunu silebilirsin.")
DISK_FULL = "Diskte yer kalmadı. Biraz yer açıp yeniden dene."


class CaseError(ValueError):
    """A problem with the user's input; the message is shown to them."""


class CaseNotFound(LookupError):
    """No such case (any more)."""


class CaseBusy(RuntimeError):
    """The case is in a state where this cannot be done now; the message is shown to the user."""


class MisalignedScans(RuntimeError):
    """The four sequences do not lie on the same grid."""


def is_disk_full(exc: BaseException | None) -> bool:
    return isinstance(exc, OSError) and exc.errno in (errno.ENOSPC, getattr(errno, "EDQUOT", None))


def explain(exc: Exception) -> str:
    """Why an analysis failed, in words the user can act on where we know the cause."""
    if is_disk_full(exc):
        return DISK_FULL
    if isinstance(exc, MemoryError) or "not enough memory" in str(exc) or "out of memory" in str(exc):
        return "Bilgisayarın belleği yetmedi. Diğer programları kapatıp yeniden dene."
    if isinstance(exc, (MisalignedScans, CaseError, ScanError, PrepError, PreparationFailed)):
        return DISK_FULL if getattr(exc, "code", None) == "disk_full" else str(exc)
    return f"Analiz beklenmeyen bir hatayla durdu ({type(exc).__name__}: {str(exc)[:300]})."


def explain_preparation(exc: Exception) -> str:
    """Like explain, but an unknown error is only named: its text could quote a DICOM header, so a patient."""
    known = is_disk_full(exc) or isinstance(exc, (MemoryError, CaseError, ScanError, PrepError, PreparationFailed)) \
        or "out of memory" in str(exc) or "not enough memory" in str(exc)
    return explain(exc) if known else f"Hazırlık beklenmeyen bir hatayla durdu ({type(exc).__name__})."


def _numbers_in(part, keys: tuple[str, ...]) -> bool:
    return isinstance(part, dict) and all(isinstance(part.get(k), (int, float)) and math.isfinite(part[k]) for k in keys)


def _is_sound(case: dict) -> bool:
    """Do the fields that comparisons, reports and exports calculate with hold what they should?

    A finished case with half its measurements would otherwise fail much later, in the middle of a PDF.
    Fields that older versions did not write may be missing; they may not be something else.
    """
    texts = all(case.get(k) is None or isinstance(case[k], str) for k in ("patient", "study_date", "summary", "error"))
    lists = all(isinstance(case.get(k, []), list) and all(isinstance(item, dict) for item in case.get(k, []))
                for k in ("warnings", "reviews"))
    parts = all(case.get(k) is None or isinstance(case[k], dict)
                for k in ("review", "model", "provenance", "correction", "stability", "preparation"))
    if not (texts and lists and parts):
        return False
    analyses = [case.get("analysis")] if case["status"] == "done" else []
    if case.get("correction"):
        analyses.append(case["correction"].get("analysis"))
    return all(_is_sound_analysis(a) for a in analyses)


def _is_sound_analysis(analysis) -> bool:
    if not isinstance(analysis, dict) or not isinstance(analysis.get("lesions", []), list) \
            or not isinstance(analysis.get("has_tumor"), bool) or "diameters_mm" not in analysis:
        return False
    return all(
        isinstance(part, dict) and _numbers_in(part.get("volumes_cm3"), REGIONS)
        and all(part.get(k) is None or _numbers_in(part[k], ("long", "short")) for k in ("diameters_mm", "et_diameters_mm"))
        for part in (analysis, *analysis.get("lesions", [])))


def has_images(case: dict) -> bool:
    """False for a case from raw files whose preparation never finished."""
    return case.get("shape") != []


def reference_scan(folder: Path) -> Path:
    """The image that stands for the case's grid and brain area: FLAIR, or the first one there is."""
    paths = [folder / f"{m}.nii.gz" for m in ("flair", "t1ce", "t1", "t2")]
    return next((p for p in paths if p.is_file()), paths[0])


def model_inputs(folder: Path) -> list[Path | None]:
    """The four files in the model's order, None where a sequence is missing."""
    paths = [folder / f"{m}.nii.gz" for m in MODALITIES]
    return [p if p.is_file() else None for p in paths]


def clean_text(value: str | None) -> str:
    """Trimmed text that can be written to a UTF-8 file."""
    value = (value or "").strip()
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:      # half of a surrogate pair, e.g. from a cut-off emoji
        raise CaseError("Metinde kaydedilemeyen bozuk bir karakter var.") from None
    return value


def clean_patient(value: str | None) -> str | None:
    """Free-text patient label: trimmed, empty -> None."""
    value = clean_text(value)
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


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def new_case(case_id: str, name: str, shape, **fields) -> dict:
    """A complete case.json: every key exists from the start."""
    return {
        "id": case_id, "name": name, "status": "queued", "created_at": now(), "shape": [int(n) for n in shape],
        "error": None, "analysis": None, "summary": None, "review": None, "model": None,
        **{key: list(value) if isinstance(value, list) else value for key, value in _DEFAULTS.items()},
        **fields,
    }


def measure(labels: np.ndarray, affine: np.ndarray, scan_path: Path, source: str = "model") -> tuple[dict, str]:
    """(analysis, summary sentence) of a mask drawn by ``source`` ("model" or "corrected"). The scan's brain area (non-zero voxels) locates the midline."""
    brain = np.asarray(nib.load(scan_path, mmap=False).dataobj) > 0
    analysis = analyze_segmentation(labels, affine, brain_mask=brain)
    return analysis, summary_sentence(analysis, source)


def load_mask(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """(labels, affine) of a mask file written by this program."""
    image = nib.load(path, mmap=False)
    return np.asarray(image.dataobj), image.affine


def _require_one_grid(folder: Path) -> None:
    """The model stacks the four sequences voxel on voxel; with different positions the mask would be wrong."""
    images = [nib.load(path, mmap=False) for path in model_inputs(folder) if path]
    if not all(same_grid(image.affine, images[0].affine, images[0].shape) for image in images):
        raise MisalignedScans("Dört sekansın konum bilgisi (affine) aynı değil, yani çekimler birbirine hizalı değil. "
                              "Hizasız çekimlerde çizim yanlış olacağı için analiz yapılmadı.")


def _count_from_feet(analysis: dict, summary: str) -> tuple[dict, str]:
    """An older analysis of a head-first scan with its slice numbers turned around, and the summary to match."""
    analysis = copy.deepcopy(analysis)
    whole = analysis.get("diameters_mm")
    if whole:
        old, count = whole["slice_index"], whole["num_slices"]
        summary = (summary or "").replace(f"(kesit {old + 1}/{count})", f"(kesit {count - old}/{count})")
    for part in (analysis, *analysis.get("lesions", [])):
        for diameters in (part.get("diameters_mm"), part.get("et_diameters_mm")):
            if diameters:
                diameters["slice_index"] = diameters["num_slices"] - 1 - diameters["slice_index"]
    return analysis | {"inferior_first": True}, summary


def modernized(case: dict, flair_path: Path) -> dict:
    """The fields of a case saved by an older version that would mislead today; {} for nearly every case.

    Two things changed: slices were numbered in file order, which is upside down for a head-first scan
    (the viewer always counted from the feet), and the summary of a correction could say "Model ...".
    """
    correction = case["correction"] or {}
    changed = {}
    if correction.get("analysis") and (correction.get("summary") or "").startswith("Model "):
        correction = correction | {"summary": summary_sentence(correction["analysis"], "corrected")}
        changed["correction"] = correction
    old = [part for part in (case, correction) if part.get("analysis") and not part["analysis"].get("inferior_first")]
    if old and "I" in nib.aff2axcodes(nib.load(flair_path, mmap=False).affine):
        for part in old:
            analysis, summary = _count_from_feet(part["analysis"], part.get("summary"))
            if part is case:
                changed |= {"analysis": analysis, "summary": summary}
            else:
                changed["correction"] = correction | {"analysis": analysis, "summary": summary}
    return changed


def checked_images(scans: dict[str, Scan], prepared_here: bool = False) -> tuple[dict[str, nib.Nifti1Image], list[dict]]:
    """(images on one common grid, warnings) of the sequences of a case, or CaseError when they cannot be used."""
    shapes = {m: scan.data.shape for m, scan in scans.items()}
    if len(set(shapes.values())) != 1:
        listing = ", ".join(f"{_LABELS[m]} {s}" for m, s in shapes.items())
        raise CaseError("Dört sekansın boyutları aynı olmalı (aynı hastanın hizalanmış çekimleri). "
                        f"Yüklenen boyutlar: {listing}.")
    reference = next(iter(scans.values()))
    # Rounding differences between exports: use one and the same position, because the
    # model's file reader refuses to stack sequences whose affines are not identical.
    scans = {m: scan._replace(affine=reference.affine)
             if same_grid(scan.affine, reference.affine, reference.data.shape) else scan for m, scan in scans.items()}
    problem = input_problem({m: scan.data for m, scan in scans.items()})
    if problem:
        raise CaseError(problem)
    images = {m: clean_image(scan) for m, scan in scans.items()}
    # Unusual input that does not stop the analysis (see backend/quality.py).
    unplaced = [m for m, scan in scans.items() if not scan.placed]
    return images, (orientation_warnings(unplaced)
                    + quality_warnings({m: sequence_facts(images[m], scans[m].data) for m in images}, prepared_here))


def _corrected_labels(scan: Scan, shape: tuple[int, ...], affine: np.ndarray) -> np.ndarray:
    """The drawing as a uint8 label map on the case's grid, or CaseError."""
    try:
        labels = onto_grid(scan, shape, affine)
    except ScanError as exc:
        raise CaseError(str(exc)) from exc
    if not np.isin(labels, LABEL_VALUES).all():
        raise CaseError("Düzeltme maskesinde yalnızca 0, 1, 2 ve 4 değerleri olabilir.")
    return labels.astype(np.uint8)


class CaseStore:
    def __init__(self, cases_dir: Path, models_dir: Path):
        self.cases_dir = Path(cases_dir)
        self.models_dir = Path(models_dir)
        lock_folder(self.cases_dir)     # before _recover: another copy may be working in this folder
        # One analysis at a time: two 3D inferences in parallel would exhaust memory.
        self._analysis_lock = threading.Lock()
        # Held for every read and write of a case.json. Reads need it too: Windows cannot replace a file
        # while another thread has it open.
        self._file_lock = threading.RLock()
        # Ids with work queued or running in this process. A case.json that says
        # "running" after a server restart is stale; only this set says what is really busy.
        self._active: set[str] = set()
        # What is known in memory but not (yet) in case.json: the progress of a running analysis,
        # or a failure that could not be saved because the disk is full. Laid over the file when reading.
        self._live: dict[str, dict] = {}
        # Raw scans of cases whose preparation has not run yet. The files are in a temporary folder.
        self._raw: dict[str, RawScans] = {}
        self._recover()

    def _recover(self) -> None:
        """Tidy up after a crash or a power cut. Runs once, before any request."""
        for path in list(self.cases_dir.iterdir()):
            if path.name.startswith((UPLOADING, _DELETING, IMPORTING)):
                shutil.rmtree(path, ignore_errors=True)
            elif path.is_dir() and not path.is_symlink() and self.case_dir(path.name):
                for leftover in path.glob(f"{_PARTIAL}*"):
                    leftover.unlink(missing_ok=True) if not leftover.is_dir() else shutil.rmtree(leftover, True)
                self._recover_case(path.name)

    def _recover_case(self, case_id: str) -> None:
        case = self.get(case_id)
        if case.get("broken"):
            return
        self._drop_unused_masks(case_id)
        try:
            changed = modernized(case, reference_scan(self.cases_dir / case_id))
            if changed:
                case = self._update(case_id, **changed)
        except Exception:  # noqa: BLE001 - an unreadable scan or a full disk must not stop the program from starting
            pass
        fields = {}
        if case["status"] in ("queued", "running"):
            fields |= {"status": "failed", "error": INTERRUPTED if has_images(case) else NOT_PREPARED, "progress": None}
        if (case["stability"] or {}).get("status") == "running":
            fields["stability"] = {**case["stability"], "status": "failed", "error": INTERRUPTED}
        if fields:
            self._finish(case_id, fields)

    # ---- reading ---------------------------------------------------------
    def case_dir(self, case_id: str) -> Path | None:
        """The case folder, or None. Ids are validated so they can never escape cases_dir."""
        if not _ID_PATTERN.fullmatch(case_id or ""):
            return None
        path = self.cases_dir / case_id
        return path if (path / "case.json").is_file() else None

    def get(self, case_id: str) -> dict | None:
        with self._file_lock:
            path = self.case_dir(case_id)
            return self._read(path) | self._live.get(case_id, {}) if path else None

    @staticmethod
    def _read(folder: Path) -> dict:
        """The case in ``folder``. An unreadable case.json gives a stand-in, so it can be seen and deleted."""
        try:
            case = json.loads(patiently((folder / "case.json").read_bytes))
            # The four keys every screen relies on; anything else may be missing in old files.
            if case["id"] != folder.name or not all(isinstance(case[k], str) for k in ("name", "status", "created_at")):
                raise ValueError("not a case")
            if not _is_sound(case):
                raise ValueError("incomplete case")
        except (OSError, ValueError, KeyError, TypeError):
            created = datetime.fromtimestamp(folder.stat().st_mtime).isoformat(timespec="seconds")
            return new_case(
                folder.name, f"Bozuk vaka {folder.name[-6:]}", (), status="failed", created_at=created, broken=True,
                error="Vaka kaydı bozuk (case.json okunamıyor ya da eksik). Görüntü dosyaları klasörde duruyor; vakayı silebilirsin.",
            )
        for key, default in _DEFAULTS.items():
            case.setdefault(key, list(default) if isinstance(default, list) else default)
        return case

    def all(self) -> list[dict]:
        """Every case, newest first."""
        cases = []
        for meta in self.cases_dir.glob("*/case.json"):
            if meta.parent.name.startswith("."):    # an upload or delete in progress
                continue
            case = self.get(meta.parent.name)
            if case:                                # None: deleted since the folder was listed
                cases.append(case)
        return sorted(cases, key=lambda c: c["created_at"], reverse=True)

    def list(self) -> list[dict]:
        return [{k: case.get(k) for k in _LIST_KEYS} for case in self.all()]

    # ---- writing -----------------------------------------------------------
    def _write_json(self, case: dict) -> None:
        """Replace case.json in one step, so a crash leaves either the old or the new file."""
        path = self.cases_dir / case["id"] / "case.json"
        tmp = path.with_name(f"{_PARTIAL}case.json")
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(case, f, ensure_ascii=False, indent=2)
                f.flush()
                os.fsync(f.fileno())
            patiently(tmp.replace, path)
        finally:
            tmp.unlink(missing_ok=True)

    def _update(self, case_id: str, live: dict | None = None, **fields) -> dict:
        """Change some fields of case.json, re-reading it first.

        Re-reading inside the lock matters: the radiologist may edit the patient label
        or save a review while the (slow) analysis runs, and that edit must not be lost.
        ``live`` replaces the in-memory layer once the file is written (default: leave it).
        """
        with self._file_lock:
            path = self.case_dir(case_id)
            if path is None:
                raise CaseNotFound(case_id)
            case = self._read(path)
            if case.get("broken"):
                raise CaseBusy("Vaka kaydı bozuk olduğu için değiştirilemez.")
            case.update(fields)
            self._write_json(case)
            if live is not None:
                self._live.pop(case_id, None)
                if live:
                    self._live[case_id] = live
            return self.get(case_id)

    def _finish(self, case_id: str, fields: dict) -> None:
        """Save the outcome of a job. Never raises: if even that fails, the reason is kept in memory."""
        try:
            self._update(case_id, live={}, **fields)
        except CaseNotFound:
            pass
        except Exception as exc:  # noqa: BLE001
            if "stability" in fields and "status" not in fields:
                failed = {"stability": {**fields["stability"], "status": "failed", "error": explain(exc)}}
            else:
                failed = {"status": "failed", "error": explain(exc), "progress": None}
            with self._file_lock:
                self._live[case_id] = failed

    # ---- creating --------------------------------------------------------
    def create(self, name: str, uploads: dict[str, BinaryIO],
               patient: str | None = None, study_date: str | None = None) -> dict:
        """Validate four uploaded scans (open binary files) and store them as a new case (status: queued)."""
        name = clean_text(name)[:80]
        patient, study_date = clean_patient(patient), clean_study_date(study_date)
        case_id = self._new_id()
        staging = Path(tempfile.mkdtemp(dir=self.cases_dir, prefix=UPLOADING))
        try:
            scans = {}
            for modality in MODALITIES:
                raw = staging / f"{_PARTIAL}{modality}"
                copy_limited(uploads[modality], raw, _LABELS[modality])
                scans[modality] = read_scan(raw, _LABELS[modality])
                raw.unlink()
            images, warnings = checked_images(scans)
            for modality, image in images.items():
                nib.save(image, staging / f"{modality}.nii.gz")
            case = new_case(
                case_id, name or f"Vaka {case_id[-6:]}", scans["flair"].data.shape,
                patient=patient, study_date=study_date, progress={"stage": "queued"}, warnings=warnings,
            )
            self.add_folder(staging, case)
            return case
        except ScanError as exc:
            raise CaseError(str(exc)) from exc
        finally:
            shutil.rmtree(staging, ignore_errors=True)      # already moved away when everything went well

    @staticmethod
    def _new_id() -> str:
        return f"{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"

    def create_from_raw(self, name: str, raw: RawScans, patient: str | None = None, study_date: str | None = None) -> dict:
        """A new case (reserved, status: queued) whose images are still to be prepared by ``analyze``.

        On success the store owns ``raw`` and discards it; after an exception it is still the caller's.
        """
        name = clean_text(name)[:80]
        patient, study_date = clean_patient(patient), clean_study_date(study_date)
        case_id = self._new_id()
        staging = Path(tempfile.mkdtemp(dir=self.cases_dir, prefix=UPLOADING))
        try:
            case = new_case(case_id, name or f"Vaka {case_id[-6:]}", (), patient=patient, study_date=study_date,
                            progress={"stage": "queued"})
            with self._file_lock:       # never visible without being busy
                self.add_folder(staging, case)
                self._active.add(case_id)
                self._raw[case_id] = raw
            return case
        finally:
            shutil.rmtree(staging, ignore_errors=True)

    def add_folder(self, staging: Path, case: dict) -> None:
        """Turn a prepared folder into a case. One rename, so a half-made case is never visible."""
        (staging / "case.json").write_text(json.dumps(case, ensure_ascii=False, indent=2), encoding="utf-8")
        patiently(staging.rename, self.cases_dir / case["id"])

    # ---- analysing -------------------------------------------------------
    def reserve(self, case_id: str) -> None:
        """Mark a case as busy *before* its analysis thread starts, so it cannot be deleted in between."""
        with self._file_lock:
            if case_id in self._active:
                raise CaseBusy("Bu vaka üzerinde zaten bir hesaplama sürüyor.")
            self._active.add(case_id)

    def _release(self, case_id: str) -> None:
        with self._file_lock:
            self._active.discard(case_id)

    def requeue(self, case_id: str) -> dict:
        """Put a failed case back in the queue (and reserve it)."""
        self.reserve(case_id)
        try:
            case = self.get(case_id)
            if case is None:
                raise CaseNotFound(case_id)
            if case["status"] != "failed":
                raise CaseBusy("Yalnızca başarısız olan analiz yeniden denenebilir.")
            if not has_images(case):    # never made, and the raw files are gone
                raise CaseBusy(NOT_PREPARED)
            return self._update(case_id, live={}, status="queued", error=None, progress={"stage": "queued"})
        except Exception:
            self._release(case_id)
            raise

    def _show_progress(self, case_id: str, stage: str, **count: int) -> None:
        """Progress is for the screen only, so it stays in memory. ``count``: done and total."""
        if stage in STAGES:
            with self._file_lock:
                self._live[case_id] = {"status": "running", "progress": {"stage": stage, **count}}

    def analyze(self, case_id: str) -> None:
        """Prepare raw scans if the case has any, run the model and write the result into case.json.

        Never raises: a failure is recorded on the case so the UI can show it.
        """
        with self._file_lock:
            self._active.add(case_id)
        try:
            with self._analysis_lock:
                self._finish(case_id, self._prepare(case_id) or self._run_model(case_id))
        finally:
            self._release(case_id)

    def _prepare(self, case_id: str) -> dict | None:
        """Turn raw scans into the images of the case. Returns the fields of a failure, or None when all is well."""
        with self._file_lock:
            raw = self._raw.pop(case_id, None)
        if raw is None:
            return None
        folder = self.cases_dir / case_id
        try:
            paths, preparation = prepare_raw(
                raw, lambda stage, done, total: self._show_progress(case_id, stage, done=done, total=total))
            # Through the same door as an upload: only voxels and position, checked again.
            images, warnings = checked_images({m: read_scan(paths[m], _LABELS[m]) for m in MODALITIES if m in paths},
                                              prepared_here=preparation is not None)
            fields = {"warnings": warnings, "preparation": preparation}
            if preparation:
                fields["warnings"] = preparation_warnings(preparation["warnings"]) + warnings
                fields["provenance"] = {"preparation": preparation_settings(preparation)}
            for modality, image in images.items():
                partial = folder / f"{_PARTIAL}{modality}.nii.gz"
                try:
                    nib.save(image, partial)
                    patiently(partial.replace, folder / f"{modality}.nii.gz")
                finally:
                    self._discard(partial)
            # The shape is written last: a case without one has no complete set of images.
            self._update(case_id, shape=[int(n) for n in next(iter(images.values())).shape], **fields)
            return None
        except Exception as exc:  # noqa: BLE001 - every failure must reach the UI
            for modality in MODALITIES:
                self._discard(folder / f"{modality}.nii.gz")
            failure = dict(status="failed", progress=None, error=explain_preparation(exc))
            if getattr(exc, "preparation", None):
                failure |= {"preparation": exc.preparation, "warnings": preparation_warnings(exc.preparation["warnings"])}
            return failure
        finally:
            raw.discard()

    def _run_model(self, case_id: str) -> dict:
        """The fields analysis adds to case.json: measurements on success, the reason on failure."""
        folder = self.cases_dir / case_id
        partial = folder / f"{_PARTIAL}seg.nii.gz"
        try:
            self._show_progress(case_id, "prepare")
            model_path = find_model(self.models_dir)
            if model_path is None:
                raise RuntimeError("Model dosyası bulunamadı.")
            if problem := describe_model(self.models_dir)["problem"]:
                raise CaseError(problem)
            _require_one_grid(folder)
            # Hashed right before and right after: the result must belong to exactly these weights.
            sha256 = sha256_file(model_path)
            model = describe_model(self.models_dir)
            provenance = describe_run(folder, sha256, checkpoint_settings(model_path))
            preparation = (self.get(case_id)["provenance"] or {}).get("preparation")
            if preparation:
                provenance["preparation"] = preparation
            used = predict_case(model_path, model_inputs(folder), partial,
                                progress=lambda stage, *_: self._show_progress(case_id, stage))
            if used:                    # what really ran, in the words of the code that ran it
                provenance["settings"] |= {"modalities": used["modalities"], **used["postprocess"]}
            if sha256_file(model_path) != sha256 or model["sha256"] != sha256:
                raise RuntimeError("Model dosyası analiz sırasında değişti; sonuç kaydedilmedi. Yeniden dene.")

            self._show_progress(case_id, "measure")
            labels, affine = load_mask(partial)
            analysis, summary = measure(labels, affine, reference_scan(folder))
            patiently(partial.replace, folder / "seg.nii.gz")
            return dict(status="done", error=None, progress=None, analysis=analysis, summary=summary, model=model,
                        provenance=provenance, finished_at=now())
        except Exception as exc:  # noqa: BLE001 - every failure must reach the UI
            return dict(status="failed", progress=None, error=explain(exc))
        finally:
            self._discard(partial)

    @staticmethod
    def _discard(path: Path) -> None:
        try:
            path.unlink(missing_ok=True)
        except OSError:         # still open somewhere (Windows); removed at the next start
            pass

    # ---- stability -----------------------------------------------------------
    def start_stability(self, case_id: str) -> bool:
        """Reserve a finished case for the stability map. False if there is nothing to do (running or done)."""
        case = self.get(case_id)
        if case is None:
            raise CaseNotFound(case_id)
        if (case["stability"] or {}).get("status") in ("running", "done"):
            return False
        if case["status"] != "done":
            raise CaseBusy("Kararlılık haritası yalnızca analizi tamamlanmış vakalar için hesaplanır.")
        # The map says how firmly *this* mask was drawn, so it must come from the same weights.
        if (case["provenance"] or {}).get("model_sha256") != describe_model(self.models_dir)["sha256"]:
            raise CaseBusy("Bu vaka şu anki model dosyasıyla analiz edilmemiş; kararlılık haritası karşılaştırılamaz.")
        self.reserve(case_id)
        try:
            self._update(case_id, live={}, stability=self._stability("running"))
        except Exception:
            self._release(case_id)
            raise
        return True

    @staticmethod
    def _stability(status: str, **fields) -> dict:
        return {"status": status, "error": None, "views": STABILITY_VIEWS,
                "volumes_cm3": None, "disagree_cm3": None, **fields}

    def compute_stability(self, case_id: str) -> None:
        """Run the model on mirrored views and store where they disagree. Never raises, like analyze()."""
        folder = self.cases_dir / case_id
        partial = folder / f"{_PARTIAL}stability.nii.gz"
        try:
            with self._analysis_lock:
                try:
                    from src.brats.stability import stability_map

                    model_path = find_model(self.models_dir)
                    wanted = self.get(case_id)["provenance"]["model_sha256"]
                    if model_path is None or sha256_file(model_path) != wanted:
                        raise RuntimeError("Model dosyası değişti; kararlılık haritası hesaplanmadı.")
                    result = stability_map(model_path, model_inputs(folder), partial)
                    if sha256_file(model_path) != wanted:
                        raise RuntimeError("Model dosyası hesap sırasında değişti; sonuç kaydedilmedi.")
                    patiently(partial.replace, folder / "stability.nii.gz")
                    known = {k: result[k] for k in ("views", "volumes_cm3", "disagree_cm3") if k in result}
                    outcome = self._stability("done", **known)
                except Exception as exc:  # noqa: BLE001
                    outcome = self._stability("failed", error=explain(exc))
                self._finish(case_id, {"stability": outcome})
        finally:
            self._discard(partial)
            self._release(case_id)

    # ---- correcting ------------------------------------------------------------
    def save_correction(self, case_id: str, drawing: Path) -> dict:
        """Store the radiologist's corrected mask and measure it. The model's own mask stays as it is."""
        folder = self._require_done(case_id)
        try:
            scan = read_scan(drawing, "Düzeltme")
        except ScanError as exc:
            raise CaseError(str(exc)) from exc
        model_labels, affine = load_mask(folder / "seg.nii.gz")
        labels = _corrected_labels(scan, model_labels.shape, affine)

        analysis, summary = measure(labels, affine, reference_scan(folder), "corrected")
        dice = dice_per_region(brats_labels_to_regions(labels), brats_labels_to_regions(model_labels))
        voxel_cm3 = float(np.prod(nib.affines.voxel_sizes(affine))) / 1000.0
        correction = {
            "saved_at": now(), "analysis": analysis, "summary": summary,
            "dice_vs_model": dict(zip(REGIONS, dice)),
            "changed_cm3": float(np.count_nonzero(labels != model_labels)) * voxel_cm3,
        }

        # Every revision gets its own file and case.json names the current one. So writing case.json (one step) switches
        # mask and numbers together; a crash before it leaves the old pair, and an unused file for _recover.
        partial = folder / f"{_PARTIAL}{uuid.uuid4().hex[:6]}-seg_corrected.nii.gz"
        try:
            nib.save(nib.Nifti1Image(labels, affine), partial)
            with open(partial, "r+b") as f:     # really on the disk before case.json mentions it
                os.fsync(f.fileno())
            with self._file_lock:
                case = self.get(case_id)
                if case is None:
                    raise CaseNotFound(case_id)
                # Counted separately from `correction`, so a number is not used again after an undo.
                revision = case.get("correction_count", 0) + 1
                name = f"seg_corrected-{revision}.nii.gz"
                try:
                    patiently(partial.replace, folder / name)
                    self.drop_changes(case_id)
                    return self._update(case_id, correction=correction | {"revision": revision, "file": name},
                                        correction_count=revision)
                finally:
                    self._drop_unused_masks(case_id)
        finally:
            self._discard(partial)

    def _drop_unused_masks(self, case_id: str) -> None:
        """Remove corrected masks that case.json does not (or no longer) name."""
        with self._file_lock:
            case = self.get(case_id)
            if case is None or case.get("broken"):      # not known what is needed, so keep everything
                return
            used = corrected_mask_file(case) if case["correction"] else None
            folder = self.cases_dir / case_id
            for path in [folder / CORRECTED_MASK, *folder.glob("seg_corrected-*.nii.gz")]:
                if path.name != used:
                    self._discard(path)

    def delete_correction(self, case_id: str) -> dict:
        """Go back to the model's own mask and measurements."""
        self._require_done(case_id)
        with self._file_lock:
            case = self._update(case_id, correction=None)
            self.drop_changes(case_id)
            self._drop_unused_masks(case_id)
        return case

    def _require_done(self, case_id: str) -> Path:
        case = self.get(case_id)
        if case is None:
            raise CaseNotFound(case_id)
        if case["status"] != "done":
            raise CaseBusy("Düzeltme yalnızca analizi tamamlanmış vakalarda yapılabilir.")
        return self.cases_dir / case_id

    # ---- shared with the change maps and exports ------------------------------
    @contextmanager
    def one_at_a_time(self) -> Iterator[None]:
        """Heavy work waits here for its turn: preparing, the model and registration never run side by side."""
        with self._analysis_lock:
            yield

    @contextmanager
    def unchanging(self) -> Iterator[None]:
        """Nobody corrects or deletes a case while this is held. For a moment only."""
        with self._file_lock:
            yield

    def snapshot(self, case_id: str, files: dict[str, Path]) -> dict:
        """Copy files of a finished case at one moment, so a correction or deletion cannot change them half way.

        ``files``: name -> target; the name "mask" is the drawing that counts now. Returns the case of that moment.
        """
        with self._file_lock:
            case = self.get(case_id)
            if case is None:
                raise CaseNotFound(case_id)
            for name, target in files.items():
                if name == "mask":
                    name = corrected_mask_file(case) if measurement_source(case) == "corrected" else "seg.nii.gz"
                shutil.copyfile(self.cases_dir / case_id / name, target)
            return case

    def drop_changes(self, case_id: str) -> None:
        """Delete every change map this case is part of: the case is gone or its drawing has changed."""
        with self._file_lock:
            for folder in list(self.cases_dir.glob(f"*/{CHANGE_FOLDER}*")):
                try:
                    record = json.loads((folder / CHANGE_RECORD).read_text(encoding="utf-8"))
                    involved = case_id in (record["earlier"], record["later"])
                except (OSError, ValueError, KeyError, TypeError):
                    involved = True             # unreadable: worth nothing, and it may be about this case
                if involved:
                    shutil.rmtree(folder, ignore_errors=True)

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
        with self._file_lock:
            path = self.case_dir(case_id)
            if path is None:
                raise CaseNotFound(case_id)
            if self.is_busy(case_id):
                raise CaseBusy("Analiz sürerken vaka silinemez. Bitmesini bekle.")
            # Belt and braces: the id pattern already forbids "/" and "..", but never follow a
            # symlink out of cases_dir and never delete anything that is not a direct child.
            if path.is_symlink() or path.resolve().parent != self.cases_dir.resolve():
                raise CaseNotFound(case_id)
            # Rename first (atomic), so a half-deleted folder never shows up as a broken case.
            trash = self.cases_dir / f"{_DELETING}{case_id}-{uuid.uuid4().hex[:6]}"
            patiently(path.rename, trash)
            self._live.pop(case_id, None)
            self.drop_changes(case_id)
        shutil.rmtree(trash, ignore_errors=True)

    # ---- reviewing -------------------------------------------------------
    def set_review(self, case_id: str, verdict: str, note: str) -> dict:
        """Save the radiologist's verdict. Earlier ones move to ``reviews`` and are never removed."""
        note = clean_text(note)[:2000]
        with self._file_lock:
            case = self.get(case_id)
            if case is None:
                raise CaseNotFound(case_id)
            history = case["reviews"] + ([case["review"]] if case["review"] else [])
            return self._update(case_id, reviews=history, review={
                "verdict": verdict, "note": note, "saved_at": now(),
                # Which mask was judged: 0 = the model's own, n = correction revision n.
                "correction_revision": (case["correction"] or {}).get("revision", 0),
            })
