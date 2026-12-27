"""Raw hospital files between "chosen" and "matched": which series are there, and which is the FLAIR, T1, ...?

The files lie in ``cases_dir/.ithalat-*``. They hold the patient's name and show the face, so the folder is deleted
as soon as the case has its prepared images, when the user cancels, after an hour, when the program closes, and (if it
crashed) at its next start. Series descriptions and file names stay in memory: the screen shows them, no file does.
"""

from __future__ import annotations

import io
import logging
import shutil
import tempfile
import threading
import uuid
import warnings
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom
from PIL import Image

from backend.cases import IMPORTING, CaseError
from backend.scans import ScanError, _check_affine, has_orientation, is_complete, is_sound_nifti
from backend.uploads import sort_files
from src.brats.data import MODALITIES
from src.prep.dicom import MAX_SERIES_VOXELS, MIN_SLICES, Series, middle_slice, scan_folder
from src.prep.errors import PrepError
from src.prep.series import guess_roles, role_from_name, studies

logger = logging.getLogger(__name__)

LIFETIME = timedelta(minutes=60)
CHECK_SECONDS = 30.0
MAX_OPEN = 4                # more forgotten ones than this and the oldest goes: a study is hundreds of MB
PREVIEW_SIDE = 384

# pydicom quotes odd header values in its warnings, and those could be a name. Nothing from a header is ever logged.
pydicom.config.settings.reading_validation_mode = pydicom.config.IGNORE
warnings.filterwarnings("ignore", module=r"(pydicom|highdicom)\b")
for _name in ("pydicom", "highdicom"):
    logging.getLogger(_name).setLevel(logging.CRITICAL)


class ImportNotFound(LookupError):
    """No such import: cancelled, used, or expired."""


@dataclass
class RawVolume:
    """One uploaded NIfTI file."""

    key: str
    path: Path
    name: str                   # as uploaded; for the screen only
    problem: str | None = None
    num_slices: int = 0
    placed: bool = True         # False: the file does not say which side is left
    voxel_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    plane: str = "axial"


Source = Series | RawVolume


@dataclass
class Study:
    key: str
    study_date: str | None
    series: dict[str, Source]
    guess: dict[str, dict | None]
    label: str | None = None    # the folder it came from, where the files give no date


@dataclass
class Import:
    id: str
    folder: Path
    expires_at: datetime
    studies: dict[str, Study] = field(default_factory=dict)

    def public(self) -> dict:
        return {
            "id": self.id, "expires_at": self.expires_at.astimezone().isoformat(timespec="seconds"),
            "studies": [{"key": s.key, "study_date": s.study_date, "label": s.label, "guess": s.guess,
                         "series": [_describe(source) for source in s.series.values()]}
                        for s in self.studies.values()],
        }

    def find(self, key: str) -> Source:
        for study in self.studies.values():
            if key in study.series:
                return study.series[key]
        raise ImportNotFound(key)

    def choose(self, study_key: str, roles: dict[str, str | None]) -> dict[str, Source]:
        """The series picked for each sequence, or CaseError. Nothing is guessed here: the user decided."""
        study = self.studies.get(study_key)
        if study is None:
            raise CaseError("Seçilen çekim tarihi bulunamadı.")
        chosen = {}
        for role in MODALITIES:
            key = roles.get(role)
            if key is None:
                continue
            source = study.series.get(key)
            if source is None:
                raise CaseError("Seçilen seri bu çekimde yok.")
            if source.problem:
                raise CaseError(f"Seçilen seri kullanılamaz: {source.problem}")
            chosen[role] = source
        if not chosen:
            raise CaseError("En az bir sekans seçilmeli.")
        if len({s.key for s in chosen.values()}) < len(chosen):
            raise CaseError("Aynı seri birden çok sekans için seçilmiş. Her sekans için kendi serisini seç.")
        return chosen


# ---- describing --------------------------------------------------------------------------
def _iso_date(value: str) -> str | None:
    try:
        return datetime.strptime(value, "%Y%m%d").date().isoformat()
    except ValueError:
        return None


def _describe(source: Source) -> dict:
    if isinstance(source, RawVolume):
        return {"key": source.key, "label": source.name, "kind": "NIfTI", "num_slices": source.num_slices,
                "voxel_mm": [round(v, 3) for v in source.voxel_mm], "plane": source.plane, "contrast_agent": False,
                "problem": source.problem,
                "warnings": [] if source.placed or source.problem else [
                    {"code": "no_orientation", "message": "Hastanın yönü dosyada yazmıyor; sağ ve sol varsayılacak."}]}
    between_rows, between_columns = source.pixel_spacing
    return {
        "key": source.key, "label": source.description or source.protocol or f"Seri {source.number or '?'}",
        "kind": source.kind, "num_slices": source.num_slices,
        "voxel_mm": [round(float(v), 3) for v in (between_columns, between_rows, source.slice_spacing)],
        "plane": source.plane, "contrast_agent": source.contrast_agent, "problem": source.problem,
        "warnings": [dict(w) for w in source.warnings],
    }


def _raw_volume(path: Path, key: str, name: str) -> RawVolume:
    """Header checks of one NIfTI file; the voxels are read when the case is prepared."""
    volume = RawVolume(key, path, name)
    try:
        if not is_sound_nifti(path):
            raise ValueError
        image = nib.load(path, mmap=False)
        shape, affine = image.shape, np.asarray(image.affine, dtype=float)
        if len(shape) == 4 and shape[3] == 1:
            shape = shape[:3]
        if len(shape) != 3 or min(shape) < MIN_SLICES:
            volume.problem = "3 boyutlu bir hacim değil."
        elif np.prod([float(n) for n in shape]) > MAX_SERIES_VOXELS:
            volume.problem = "Bu program için çok büyük."
        elif image.get_data_dtype().kind not in "iuf":
            volume.problem = "Gri tonlu bir MR hacmi değil."
        elif not is_complete(path):         # now, while the user can still fetch the file again
            volume.problem = "Dosya eksik ya da bozuk (yarım kopyalanmış ya da inmiş olabilir)."
        else:
            volume.placed = has_orientation(image.header)
            _check_affine(affine, "NIfTI")
            sizes = nib.affines.voxel_sizes(affine)
            volume.voxel_mm = tuple(float(s) for s in sizes)
            # Slices lie across the coarsest direction; a cube of equal voxels counts as axial.
            axes = nib.aff2axcodes(affine)
            across = int(np.argmax(sizes)) if sizes.max() > 1.05 * sizes.min() else \
                next(i for i, a in enumerate(axes) if a in "SI")
            volume.num_slices = int(shape[across])
            volume.plane = {"R": "sagittal", "L": "sagittal", "A": "coronal", "P": "coronal"}.get(axes[across], "axial")
    except ScanError:
        volume.problem = "Konum bilgisi (affine) bozuk."
    except Exception as exc:  # noqa: BLE001 - nibabel raises many types on a broken file
        logger.info("Cannot open a NIfTI file: %s", type(exc).__name__)
        volume.problem = "Dosya okunamadı (bozuk ya da NIfTI değil)."
    return volume


def _visits(nifti: dict[Path, str]) -> list[tuple[str | None, list[tuple[Path, str]]]]:
    """NIfTI files as [(folder name or None, [(file, its name)])], one entry per visit.

    Prepared visits carry the same four names in a folder each. Only when a sequence occurs twice do the folders
    say who belongs together; otherwise a folder per sequence would tear one visit apart.
    """
    folders: dict[str, list[tuple[Path, str]]] = {}
    for path, full in sorted(nifti.items(), key=lambda item: item[1]):
        folder, _, name = full.rpartition("/")
        folders.setdefault(folder, []).append((path, name))
    roles = Counter(role_from_name(name) for files in folders.values() for _, name in files)
    if len(folders) > 1 and any(count > 1 for role, count in roles.items() if role):
        return [(folder.rpartition("/")[2] or None, files) for folder, files in folders.items()]
    return [(None, [item for files in folders.values() for item in files])]


def _guess_by_name(volumes: list[RawVolume]) -> dict[str, dict | None]:
    guess: dict[str, dict | None] = {}
    for role in MODALITIES:
        named = [v for v in volumes if not v.problem and role_from_name(v.name) == role]
        guess[role] = {"key": named[0].key, "reason": "Dosya adı."} if len(named) == 1 else None
    return guess


def _guess(series: list[Series]) -> dict[str, dict | None]:
    found = guess_roles(series)
    return {role: {"key": found[role].key, "reason": found["reasons"][role]} if found[role] else None
            for role in MODALITIES}


# ---- previews ------------------------------------------------------------------------------
def preview_png(source: Source) -> bytes:
    """The middle image of a series, so the user can check the match by eye. Raises PrepError."""
    if source.problem:
        raise PrepError("series_unusable", source.problem)
    if isinstance(source, Series):
        plane, (row_mm, column_mm) = middle_slice(source)
    else:
        try:
            image = nib.as_closest_canonical(nib.load(source.path, mmap=False))
            axis = ("sagittal", "coronal", "axial").index(source.plane)
            index = [slice(None)] * 3 + [0] * (image.ndim - 3)
            index[axis] = image.shape[axis] // 2
            plane = np.fliplr(np.rot90(np.asarray(image.dataobj[tuple(index)], dtype=np.float32)))
            column_mm, row_mm = (float(z) for a, z in enumerate(nib.affines.voxel_sizes(image.affine)) if a != axis)
        except Exception as exc:  # noqa: BLE001
            logger.info("No preview: %s", type(exc).__name__)
            raise PrepError("unreadable", "Önizleme çıkarılamadı.") from None
    plane = np.nan_to_num(plane, posinf=0.0, neginf=0.0)
    low, high = np.percentile(plane, [1, 99.5])
    grey = (np.clip((plane - low) / max(float(high - low), 1e-6), 0, 1) * 255).astype(np.uint8)
    height, width = grey.shape[0] * row_mm, grey.shape[1] * column_mm
    scale = PREVIEW_SIDE / max(height, width)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    out = io.BytesIO()
    Image.fromarray(grey).resize(size, Image.BILINEAR).save(out, "PNG")
    return out.getvalue()


def _only_archives(folder: Path) -> str | None:
    """What to tell someone who sent an archive that this program does not open."""
    kinds = {path.suffix for path in folder.iterdir()}
    if kinds & {".rar", ".7z"}:
        return "RAR ve 7z arşivleri açılamıyor. Arşivi bilgisayarında bir klasöre çıkarıp o klasörü seç (ya da ZIP yap)."
    if ".zip" in kinds:
        return "ZIP dosyasının içinden yine ZIP çıktı. İçteki ZIP'i seç ya da hepsini bir klasöre çıkarıp klasörü seç."
    return None


# ---- the open imports ------------------------------------------------------------------------
class ImportStore:
    def __init__(self, cases_dir: Path, clock: Callable[[], datetime] = datetime.now):
        self.cases_dir = Path(cases_dir)
        self._clock = clock             # wall clock: it also counts the time a laptop sleeps
        self._lock = threading.Lock()
        self._open: dict[str, Import] = {}
        self._leftovers: set[Path] = set()      # could not be deleted yet (Windows: a file still open)
        self._watcher: threading.Thread | None = None
        self._closing = threading.Event()

    def new_folder(self) -> Path:
        self.sweep()
        return Path(tempfile.mkdtemp(dir=self.cases_dir, prefix=IMPORTING))

    def discard(self, folder: Path) -> None:
        """Delete a raw folder; what cannot be deleted now is tried again."""
        shutil.rmtree(folder, ignore_errors=True)
        with self._lock:
            (self._leftovers.add if folder.exists() else self._leftovers.discard)(folder)
        self._watch()

    def open(self, folder: Path, names: dict[Path, str]) -> dict:
        """Look through received files (already in ``folder``) and remember them. The caller deletes on error."""
        dicom, nifti = sort_files(folder, names)
        found: dict[str, Study] = {}
        if any(dicom.iterdir()):
            try:
                series = scan_folder(dicom)
            except PrepError as exc:
                if exc.code == "no_dicom" and not nifti:
                    raise CaseError(_only_archives(dicom) or str(exc)) from None
                if exc.code != "no_dicom":
                    raise
                series = []
            for (_, date), visit in studies(series).items():
                key = f"v{len(found) + 1}"
                found[key] = Study(key, _iso_date(date), {s.key: s for s in visit}, _guess(visit))
        if nifti:
            number = 0
            for label, files in _visits(nifti):
                volumes = []
                for path, name in files:
                    number += 1
                    volumes.append(_raw_volume(path, f"n{number:03d}", name))
                key = f"v{len(found) + 1}"
                found[key] = Study(key, None, {v.key: v for v in volumes}, _guess_by_name(volumes), label)
        if not any(study.series for study in found.values()):
            raise CaseError("Dosyalarda MR görüntüsü bulunamadı.")
        opened = Import(uuid.uuid4().hex, folder, self._clock() + LIFETIME, found)
        with self._lock:
            self._open[opened.id] = opened
            oldest = sorted(self._open.values(), key=lambda i: i.expires_at)[:-MAX_OPEN]
            for item in oldest:
                del self._open[item.id]
        for item in oldest:
            self.discard(item.folder)
        self._watch()
        return opened.public()

    def get(self, import_id: str) -> Import:
        self.sweep()
        with self._lock:
            if import_id not in self._open:
                raise ImportNotFound(import_id)
            return self._open[import_id]

    def take(self, import_id: str) -> Import:
        """Hand an import over: from now on the caller deletes its folder (or gives it back)."""
        self.sweep()
        with self._lock:
            found = self._open.pop(import_id, None)
        if found is None:
            raise ImportNotFound(import_id)
        return found

    def give_back(self, item: Import) -> None:
        """The case was not made (e.g. a mistake in the form); the user can correct it and try again."""
        with self._lock:
            self._open[item.id] = item
        self.sweep()
        self._watch()       # the thread may have stopped while nothing was open

    def cancel(self, import_id: str) -> None:
        self.discard(self.take(import_id).folder)

    def sweep(self) -> None:
        now = self._clock()
        with self._lock:
            expired = [i for i in self._open.values() if i.expires_at <= now]
            for item in expired:
                del self._open[item.id]
            folders = [i.folder for i in expired] + list(self._leftovers)
        for folder in folders:
            shutil.rmtree(folder, ignore_errors=True)
            with self._lock:
                (self._leftovers.add if folder.exists() else self._leftovers.discard)(folder)

    def _watch(self) -> None:
        """A thread that exists only while there is something to delete later."""
        with self._lock:
            if not (self._open or self._leftovers) or self._closing.is_set() or \
                    (self._watcher and self._watcher.is_alive()):
                return
            self._watcher = threading.Thread(target=self._watch_loop, daemon=True)
            self._watcher.start()

    def _watch_loop(self) -> None:
        while not self._closing.wait(CHECK_SECONDS):
            self.sweep()
            with self._lock:
                if not (self._open or self._leftovers):
                    self._watcher = None
                    return

    def close(self) -> None:
        """The program ends: no raw file stays behind, also not one a running preparation still uses."""
        self._closing.set()
        with self._lock:
            self._open.clear()
        for folder in self.cases_dir.glob(f"{IMPORTING}*"):
            shutil.rmtree(folder, ignore_errors=True)
