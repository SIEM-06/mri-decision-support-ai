"""Read hospital DICOM: find the series in a folder and turn one series into a 3D volume.

Everything here treats the files as untrusted. A CD or ZIP from outside may be
broken on purpose or by accident, so sizes are checked before memory is used,
links are not followed and names inside a ZIP are never used as paths.

Privacy: only a fixed list of technical fields is parsed (``_TAGS``). The
patient id is read for one purpose, to notice that a folder holds more than one
patient, and is turned into a counter (0, 1, ...) right away. Nothing from the
headers is written to disk.
"""

from __future__ import annotations

import errno
import logging
import math
import os
import shutil
import struct
import zipfile
import zlib
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk
from scipy import ndimage

from src.prep.errors import PrepError

logger = logging.getLogger(__name__)

# ---- limits --------------------------------------------------------------------
# A brain study is a few hundred MB in a few thousand files; these are far above
# that, and low enough that a hostile file cannot fill the memory or the disk.
MAX_FILES = 50_000
MAX_FILE_BYTES = 2 * 1024**3
MAX_ZIP_ENTRIES = 50_000
MAX_ZIP_BYTES = 8 * 1024**3
MAX_ZIP_RATIO = 200.0              # DICOM shrinks 2-4x; black images perhaps 50x
MAX_SERIES_VOXELS = 400_000_000    # 1.6 GB as float32
MAX_SIDE = 4096
MIN_SLICES = 10                    # fewer cannot cover a brain: localizers, single images
MAX_VOLUMES_PER_SERIES = 6         # more repeats than this is a time series (perfusion, fMRI, DTI)

DISK_FULL = "Diskte yer kalmadı. Biraz yer açıp yeniden dene."

# ---- geometry tolerances -----------------------------------------------------------
SAME_POSITION_MM = 0.05
SAME_DIRECTION = 0.002             # largest difference between direction cosines
SPACING_TOLERANCE = 0.05           # slice distances may differ by this share of the usual one
MISSING_GAP = 1.5                  # a gap this many times the usual distance means a slice is missing
MAX_MISSING_SHARE = 0.10           # up to this share of slices may be missing (and is interpolated)
MAX_MISSING_RUN = 2
SHEAR_DEG = 0.3                    # a tilt between stacking direction and slice normal worth undoing

_DEFLATED = "1.2.840.10008.1.2.1.99"
_MR_CLASSES = {
    "1.2.840.10008.5.1.4.1.1.4": "MR",
    "1.2.840.10008.5.1.4.1.1.4.1": "Enhanced MR",
    "1.2.840.10008.5.1.4.1.1.4.4": "Legacy Converted Enhanced MR",
}

_TAGS = [
    "SOPClassUID", "SOPInstanceUID", "SeriesInstanceUID", "StudyInstanceUID", "StudyDate", "SeriesTime",
    "AcquisitionTime", "ContentTime", "Modality", "SeriesNumber", "SeriesDescription", "ProtocolName", "ImageType",
    "ScanningSequence", "SequenceVariant", "SequenceName", "PulseSequenceName", "MRAcquisitionType",
    "RepetitionTime", "EchoTime", "InversionTime", "EchoTrainLength", "FlipAngle", "ContrastBolusAgent",
    "ContrastBolusAgentSequence", "DiffusionBValue", "BodyPartExamined",
    "AcquisitionNumber", "TemporalPositionIdentifier", "EchoNumbers", "InstanceNumber",
    "Rows", "Columns", "NumberOfFrames", "SamplesPerPixel", "PhotometricInterpretation", "BitsAllocated",
    "PixelSpacing", "SliceThickness", "ImageOrientationPatient", "ImagePositionPatient",
    "RescaleSlope", "RescaleIntercept",
    "SharedFunctionalGroupsSequence", "PerFrameFunctionalGroupsSequence",
    "PatientID", "PatientName",       # only to tell patients apart, see _Counter
]


# ---- what the rest of the program sees ------------------------------------------------
@dataclass(frozen=True)
class Slice:
    """One 2D image of a series: which file, which frame in it, and where it lies in the patient."""

    path: Path
    frame: int
    position: tuple[float, float, float]     # mm, DICOM (LPS) coordinates of the first pixel
    along: float                             # mm along the slice normal


@dataclass(frozen=True)
class Series:
    """One 3D volume found in a folder. Technical fields only, no patient identity.

    ``problem`` is a Turkish sentence when the series cannot be used as a
    volume (localizer, colour picture, time series ...), otherwise None.
    ``warnings`` is a list of ``{"code", "message"}``.
    ``subject`` counts the patients of one scan_folder call: series with
    different numbers belong to different people.
    ``study_date`` is as in the file (YYYYMMDD) or "".
    ``description`` is free text typed at the scanner; show it, do not store it.
    """

    key: str
    description: str = ""
    protocol: str = ""
    study_date: str = ""
    time: str = ""
    subject: int = 0
    number: int | None = None
    kind: str = "MR"
    image_type: tuple[str, ...] = ()
    scanning_sequence: tuple[str, ...] = ()
    sequence_variant: tuple[str, ...] = ()
    sequence_name: str = ""
    dimension: str = ""                      # "2D" or "3D" acquisition
    tr: float | None = None
    te: float | None = None
    ti: float | None = None
    flip_angle: float | None = None
    echo_train: int | None = None
    contrast_agent: bool = False             # an agent is named; the name itself is not kept
    b_value: float | None = None
    body_part: str = ""
    rows: int = 0
    columns: int = 0
    pixel_spacing: tuple[float, float] = (0.0, 0.0)          # mm between rows, between columns
    slice_spacing: float = 0.0
    row_direction: tuple[float, float, float] = (1.0, 0.0, 0.0)
    column_direction: tuple[float, float, float] = (0.0, 1.0, 0.0)
    missing_slices: int = 0
    slices: tuple[Slice, ...] = field(default=(), repr=False)
    problem: str | None = None
    warnings: tuple[dict, ...] = ()

    @property
    def usable(self) -> bool:
        return self.problem is None

    @property
    def num_slices(self) -> int:
        return len(self.slices)

    @property
    def files(self) -> list[Path]:
        """Source files in slice order, each once."""
        return list(dict.fromkeys(s.path for s in self.slices))

    @property
    def plane(self) -> str:
        """"axial", "coronal" or "sagittal": the closest one."""
        normal = np.abs(np.cross(self.row_direction, self.column_direction))
        return ("sagittal", "coronal", "axial")[int(np.argmax(normal))]


# ---- ZIP -----------------------------------------------------------------------------
def unpack_zip(source: str | Path, target: str | Path, names: dict[Path, str] | None = None) -> int:
    """Unpack a ZIP into the new or empty folder ``target``; returns the number of files.

    ``names``, if given, is filled with written file -> its path in the archive, to show on the
    screen and to tell folders apart. It can hold the patient's name, so it must stay in memory.

    Files are written as 000001.dcm, 000002.dcm, ... Names from the archive are
    never used: they could point outside the folder, be illegal on Windows, or
    contain the patient's name. Sizes are counted while unpacking, because the
    sizes an archive declares about itself can be false.
    """
    target = Path(target)
    if target.is_symlink() or (target.exists() and (not target.is_dir() or any(target.iterdir()))):
        raise PrepError("target_not_empty", "Hedef klasör boş olmalı.")
    created = not target.exists()
    target.mkdir(parents=True, exist_ok=True)
    try:
        return _unpack(source, target, names)
    except PrepError:
        _empty(target, created)
        raise
    except (zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError, struct.error, ValueError, RuntimeError):
        _empty(target, created)
        raise PrepError("zip_broken", "ZIP dosyası bozuk ya da desteklenmeyen biçimde; açılamadı.") from None
    except OSError as exc:
        _empty(target, created)
        if exc.errno in (errno.ENOSPC, getattr(errno, "EDQUOT", None)):
            raise PrepError("disk_full", DISK_FULL) from None
        raise PrepError("zip_io", f"ZIP açılırken dosya yazılamadı ya da okunamadı ({exc.strerror}).") from None


def _empty(target: Path, remove_folder: bool) -> None:
    for item in target.iterdir():
        item.unlink(missing_ok=True)       # unpack_zip only ever writes plain files here
    if remove_folder:
        target.rmdir()


def _unpack(source: str | Path, target: Path, names: dict[Path, str] | None) -> int:
    count, total = 0, 0
    with zipfile.ZipFile(source) as archive:
        entries = [e for e in archive.infolist() if not e.is_dir()]
        if len(entries) > MAX_ZIP_ENTRIES:
            raise PrepError("zip_too_many", f"ZIP içinde çok fazla dosya var ({len(entries)}).")
        if any(e.flag_bits & 0x1 for e in entries):
            raise PrepError("zip_encrypted", "ZIP dosyası şifreli. Şifresiz bir kopya ile dene.")
        free = shutil.disk_usage(target).free
        for entry in entries:
            name = entry.filename.replace("\\", "/").rsplit("/", 1)[-1].lower()
            if name.startswith("._") or "__MACOSX" in entry.filename or name in (".ds_store", "thumbs.db"):
                continue
            suffix = next((s for s in (".nii.gz", ".nii") if name.endswith(s)), ".dcm")
            count += 1
            written = 0
            path = target / f"{count:06d}{suffix}"
            if names is not None:
                names[path] = entry.filename.replace("\\", "/")
            with archive.open(entry) as stream, open(path, "xb") as out:
                while chunk := stream.read(1024 * 1024):
                    written += len(chunk)
                    total += len(chunk)
                    if total > free:
                        raise PrepError("disk_full", DISK_FULL)
                    if written > MAX_FILE_BYTES or total > MAX_ZIP_BYTES:
                        raise PrepError("zip_too_large", "ZIP açılınca izin verilenden büyük oluyor; açılmadı.")
                    # Small files may compress extremely well; only a large ratio at a large size is a bomb.
                    if written > 64 * 1024 * 1024 and written > MAX_ZIP_RATIO * max(entry.compress_size, 1):
                        raise PrepError("zip_bomb", "ZIP içindeki bir dosya olağandışı sıkıştırılmış; açılmadı.")
                    out.write(chunk)
    if count == 0:
        raise PrepError("zip_empty", "ZIP dosyasının içinde dosya yok.")
    return count


# ---- header values that may be missing or nonsense ----------------------------------------
def _number(value) -> float | None:
    try:
        number = float(value[0] if isinstance(value, (list, tuple, pydicom.multival.MultiValue)) else value)
    except (TypeError, ValueError, IndexError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _whole(value) -> int | None:
    number = _number(value)
    return None if number is None else int(number)


def _numbers(value, count: int) -> tuple[float, ...] | None:
    try:
        result = tuple(float(v) for v in value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if len(result) == count and all(math.isfinite(v) for v in result) else None


def _text(value) -> str:
    return "" if value is None else "".join(c for c in str(value) if c.isprintable()).strip()[:128]


def _texts(value) -> tuple[str, ...]:
    if value is None or value == "":
        return ()
    return tuple(_text(v).upper() for v in ([value] if isinstance(value, str) else value))


def _first(sequence):
    return sequence[0] if sequence else None


# ---- one image ------------------------------------------------------------------------------
@dataclass
class _Image:
    """One 2D image with the fields needed to group and sort it."""

    path: Path
    frame: int
    series: str
    instance: str
    subject: int
    fields: dict
    rows: int
    columns: int
    row: tuple[float, float, float] | None
    column: tuple[float, float, float] | None
    position: tuple[float, float, float] | None
    spacing: tuple[float, float] | None
    thickness: float | None
    split: dict                    # values that can tell repeated volumes apart
    along: float = 0.0
    problem: str | None = None


class _Counter:
    """Patients -> 0, 1, 2 ... so identities never leave the reading step."""

    def __init__(self) -> None:
        self._seen: dict[str, int] = {}

    def __call__(self, ds: pydicom.Dataset) -> int:
        identity = _text(ds.get("PatientID")) or _text(ds.get("PatientName"))
        return self._seen.setdefault(identity.lower(), len(self._seen))


def _files(root: Path) -> Iterator[Path]:
    count = 0
    for folder, subfolders, names in os.walk(root, followlinks=False):
        subfolders.sort()
        for name in sorted(names):
            path = Path(folder) / name
            if name.upper() == "DICOMDIR" or name.startswith("._") or path.is_symlink() or not path.is_file():
                continue
            count += 1
            if count > MAX_FILES:
                raise PrepError("too_many_files", f"Klasörde {MAX_FILES} dosyadan fazla var; yalnızca bu çekimin klasörünü seç.")
            yield path


def _read_header(path: Path) -> pydicom.Dataset | None:
    """The fields of ``_TAGS``, or None when the file is not a DICOM image we can read."""
    try:
        size = path.stat().st_size
        if size < 132 or size > MAX_FILE_BYTES:
            return None
        with open(path, "rb") as stream:
            start = stream.read(132)
        if start[128:] == b"DICM":
            # A "deflated" file is unpacked completely while reading, whatever its size: refuse it.
            if str(pydicom.filereader.read_file_meta_info(path).get("TransferSyntaxUID", "")) == _DEFLATED:
                return None
            return pydicom.dcmread(path, stop_before_pixels=True, specific_tags=_TAGS)
        # Some old scanners write no preamble; then the file starts with group 0002 or 0008.
        if start[:2] in (b"\x02\x00", b"\x08\x00") and start[3:4] == b"\x00":
            return pydicom.dcmread(path, stop_before_pixels=True, specific_tags=_TAGS, force=True)
    except Exception as exc:  # noqa: BLE001 - pydicom also raises types of its own that derive straight from Exception
        logger.info("Skipping an unreadable file (%s)", type(exc).__name__)
    return None


def _images(ds: pydicom.Dataset, path: Path, subject: int) -> list[_Image]:
    """The 2D images of one file: one, or one per frame for multi-frame DICOM."""
    fields = {name: ds.get(name) for name in _TAGS
              if name not in ("PatientID", "PatientName", "SharedFunctionalGroupsSequence",
                              "PerFrameFunctionalGroupsSequence")}
    problem = None
    if _whole(ds.get("SamplesPerPixel", 1)) != 1 or str(ds.get("PhotometricInterpretation", "MONOCHROME2")) \
            not in ("MONOCHROME1", "MONOCHROME2"):
        problem = "Renkli görüntü (ekran görüntüsü ya da işlenmiş harita); MR kesiti değil."
    common = {
        "path": path, "series": _text(ds.get("SeriesInstanceUID")), "instance": _text(ds.get("SOPInstanceUID")),
        "subject": subject, "rows": _whole(ds.get("Rows")) or 0, "columns": _whole(ds.get("Columns")) or 0,
        "problem": problem,
    }
    split = {"echo": _number(ds.get("EchoTime")), "type": _texts(ds.get("ImageType")),
             "b": _number(ds.get("DiffusionBValue")), "acquisition": _whole(ds.get("AcquisitionNumber")),
             "temporal": _whole(ds.get("TemporalPositionIdentifier"))}
    frames = _whole(ds.get("NumberOfFrames")) or 1
    per_frame = ds.get("PerFrameFunctionalGroupsSequence")
    if frames <= 1 and not per_frame:
        orientation = _numbers(ds.get("ImageOrientationPatient"), 6)
        return [_Image(frame=0, fields=fields, row=orientation and orientation[:3], column=orientation and orientation[3:],
                       position=_numbers(ds.get("ImagePositionPatient"), 3),
                       spacing=_numbers(ds.get("PixelSpacing"), 2), thickness=_number(ds.get("SliceThickness")),
                       split=split, **common)]

    if not per_frame or len(per_frame) != frames:
        return [_Image(frame=0, fields=fields, row=None, column=None, position=None, spacing=None, thickness=None,
                       split=split, **{**common, "problem": problem or "Çok kareli dosyada kesit konumları yok."})]
    shared = _first(ds.get("SharedFunctionalGroupsSequence")) or pydicom.Dataset()
    images = []
    for index, own in enumerate(per_frame):
        def group(name: str) -> pydicom.Dataset:
            return _first(own.get(name)) or _first(shared.get(name)) or pydicom.Dataset()

        orientation = _numbers(group("PlaneOrientationSequence").get("ImageOrientationPatient"), 6)
        measures, content = group("PixelMeasuresSequence"), group("FrameContentSequence")
        timing, echo = group("MRTimingAndRelatedParametersSequence"), group("MREchoSequence")
        te = _number(echo.get("EffectiveEchoTime"))
        ti = _number(group("MRModifierSequence").get("InversionTimes"))
        diffusion = group("MRDiffusionSequence")
        # The same names as in classic files, so the rest of the code needs to know only one form.
        frame_fields = {**fields, **{k: v for k, v in {
            "EchoTime": te, "RepetitionTime": timing.get("RepetitionTime"), "FlipAngle": timing.get("FlipAngle"),
            "EchoTrainLength": timing.get("RFEchoTrainLength") or timing.get("EchoTrainLength"),
            "InversionTime": ti, "DiffusionBValue": diffusion.get("DiffusionBValue"),
        }.items() if v is not None}}
        images.append(_Image(
            frame=index, fields=frame_fields, row=orientation and orientation[:3], column=orientation and orientation[3:],
            position=_numbers(group("PlanePositionSequence").get("ImagePositionPatient"), 3),
            spacing=_numbers(measures.get("PixelSpacing"), 2), thickness=_number(measures.get("SliceThickness")),
            split={"echo": te, "type": _texts(group("MRImageFrameTypeSequence").get("FrameType")) or split["type"],
                   "b": _number(diffusion.get("DiffusionBValue")),
                   "acquisition": _whole(content.get("FrameAcquisitionNumber")),
                   "temporal": _whole(content.get("TemporalPositionIndex"))},
            **common))
    return images


# ---- from images to series ---------------------------------------------------------------------
def scan_folder(path: str | Path) -> list[Series]:
    """Find every MR series under ``path`` (searched recursively; one file is accepted too).

    Unreadable files and other kinds of DICOM (reports, CT, segmentations) are
    skipped. Series that are MR but no usable volume are returned with
    ``problem`` set, so the screen can say why they cannot be chosen.
    """
    root = Path(path)
    if not root.exists():
        raise PrepError("not_found", "Klasör bulunamadı.")
    subjects = _Counter()
    groups: dict[tuple, list[_Image]] = {}
    seen: set[tuple] = set()
    duplicates: Counter = Counter()
    found = 0
    for file in ([root] if root.is_file() else _files(root)):
        ds = _read_header(file)
        if ds is None:
            continue
        found += 1
        try:
            if ds.get("Modality") != "MR" and str(ds.get("SOPClassUID", "")) not in _MR_CLASSES:
                continue
            images = _images(ds, file, subjects(ds))
        except Exception as exc:  # noqa: BLE001 - values are parsed on access: one damaged file must not stop the study
            logger.info("Skipping a file with a broken header (%s)", type(exc).__name__)
            continue
        for image in images:
            group = (image.subject, image.series)
            # The same image exported twice (copied folders on a CD) must not count as a second volume.
            # The position is part of the test because bad anonymisers give every slice the same id.
            identity = (image.series, image.instance, image.frame, image.position)
            if image.instance and identity in seen:
                duplicates[group] += 1
                continue
            seen.add(identity)
            groups.setdefault(group, []).append(image)
    if found == 0:
        raise PrepError("no_dicom", "Klasörde okunabilen DICOM dosyası yok.")

    result: list[Series] = []
    for group, images in groups.items():
        for volume, problem, notes in _volumes(images):
            result.append(_series(volume, problem, duplicates[group], notes))
    result.sort(key=lambda s: (s.subject, s.study_date, s.number if s.number is not None else 1 << 30, s.time))
    return [replace(s, key=f"s{index:03d}") for index, s in enumerate(result, start=1)]


def _same_direction(a: _Image, b: _Image) -> bool:
    return max(abs(x - y) for x, y in zip((*a.row, *a.column), (*b.row, *b.column))) < SAME_DIRECTION


def _volumes(images: list[_Image]) -> Iterable[tuple[list[_Image], str | None, list[dict]]]:
    """Split the images of one series into volumes: (images, problem, warnings)."""
    bad = [i for i in images if i.problem]
    if bad:
        yield bad, bad[0].problem, []
    images = [i for i in images if not i.problem]
    placed = [i for i in images if _well_placed(i)]
    if len(placed) < len(images):
        yield [i for i in images if not _well_placed(i)], "Kesitlerin hastadaki konumu dosyada yazmıyor.", []

    # Slices of one volume are parallel and equally large. A localizer has three directions.
    stacks: list[list[_Image]] = []
    for image in placed:
        for stack in stacks:
            first = stack[0]
            if (first.rows, first.columns) == (image.rows, image.columns) and _same_direction(first, image) \
                    and max(abs(a - b) for a, b in zip(first.spacing, image.spacing)) < 1e-3:
                stack.append(image)
                break
        else:
            stacks.append([image])
            if len(stacks) > 12:
                yield placed, "Her kesiti ayrı yönde (döndürülmüş izdüşüm görüntüsü); hacim değil.", []
                return
    for stack in stacks:
        normal = np.cross(stack[0].row, stack[0].column)
        for image in stack:
            image.along = float(np.dot(normal, image.position))
        volumes = _split_repeats(stack)
        places = _places(stack) if _repeats(stack) > 1 else 0
        for volume in volumes:
            volume.sort(key=lambda i: i.along)
            problem, notes = None, []
            lacking = places - len(volume)
            if len(volumes) > MAX_VOLUMES_PER_SERIES:
                problem = "Aynı bölge art arda çok kez çekilmiş (perfüzyon, difüzyon ya da fMRI); anatomik hacim değil."
            elif _repeats(volume) > 1:
                problem = "Aynı konumda birden çok kesit var ve hangisinin hangi hacme ait olduğu dosyada yazmıyor."
            elif lacking > MAX_MISSING_SHARE * places:
                # A scan that was broken off, or a volume whose halves carry different numbers.
                problem = (f"Seride birden çok hacim var; bu parçada {places} kesit yerinden {lacking} tanesi boş. "
                           "Yarım bir hacim ölçülmez.")
            elif lacking > 0:
                notes.append({"code": "partial_volume",
                              "message": f"Aynı serideki öteki hacimde bulunan {lacking} kesit bunda yok; kapsam eksik olabilir."})
            if len(volumes) > 1:
                notes.append({"code": "several_volumes", "message": "Bu seride birden çok hacim var; her biri ayrı listelendi."})
            elif len(volume) == len(images) and (jumps := _number_gaps(volume)):
                notes.append({"code": "number_gaps",
                              "message": f"Kesit numaralarında {jumps} boşluk var; seri eksik dışa aktarılmış olabilir. "
                                         "Kesit aralığını kontrol et."})
            yield volume, problem, notes
            if len(volumes) > MAX_VOLUMES_PER_SERIES:
                break                    # one entry that explains the time series is enough


def _well_placed(image: _Image) -> bool:
    if None in (image.row, image.column, image.position, image.spacing):
        return False
    row, column = np.array(image.row), np.array(image.column)
    unit = abs(np.linalg.norm(row) - 1) < 0.01 and abs(np.linalg.norm(column) - 1) < 0.01
    return bool(unit and abs(row @ column) < 0.01 and all(0.05 <= s <= 20 for s in image.spacing)
                and 0 < image.rows <= MAX_SIDE and 0 < image.columns <= MAX_SIDE
                and max(abs(p) for p in image.position) < 5000)


def _repeats(stack: list[_Image]) -> int:
    """How many images lie at the same place, at most."""
    along = np.sort([i.along for i in stack])
    ends = np.searchsorted(along, along + SAME_POSITION_MM, side="right")
    return int((ends - np.arange(len(along))).max())


def _places(stack: list[_Image]) -> int:
    """How many different slice positions there are."""
    along = np.sort([i.along for i in stack])
    return 1 + int((np.diff(along) > SAME_POSITION_MM).sum())


def _number_gaps(volume: list[_Image]) -> int:
    """How many numbers are skipped between the first and the last image number (0 when the numbers say nothing)."""
    numbers = [_whole(i.fields.get("InstanceNumber")) for i in volume]
    if None in numbers or len(set(numbers)) != len(numbers):
        return 0
    return max(numbers) - min(numbers) + 1 - len(numbers)


def _split_mixed(stack: list[_Image]) -> list[list[_Image]]:
    """Two different images whose slices lie between each other's: no place is taken twice, yet it is not one volume."""
    for name, factor in (("b", 1.0), ("echo", 1.2)):
        parts: dict = {}
        for image in stack:
            parts.setdefault(image.split[name], []).append(image)
        if len(parts) < 2 or None in parts or min(map(len, parts.values())) < MIN_SLICES:
            continue
        values = sorted(parts)
        ranges = [(min(i.along for i in parts[v]), max(i.along for i in parts[v])) for v in values]
        overlap = min(high for _, high in ranges) - max(low for low, _ in ranges)
        if overlap > 0 and all(b > factor * a for a, b in zip(values, values[1:])):
            return [parts[v] for v in values]
    return [stack]


def _split_repeats(stack: list[_Image]) -> list[list[_Image]]:
    """Separate volumes that share one series number (dual echo, magnitude + phase, repeated runs)."""
    if _repeats(stack) == 1:
        return _split_mixed(stack)
    for name in ("b", "echo", "type", "temporal", "acquisition"):
        parts: dict = {}
        for image in stack:
            parts.setdefault(image.split[name], []).append(image)
        # Only a value that really separates volumes of similar size counts.
        if len(parts) > 1 and min(map(len, parts.values())) * 2 > max(map(len, parts.values())):
            return [volume for part in parts.values() for volume in _split_repeats(part)]
    return [stack]


def _series(images: list[_Image], problem: str | None, duplicates: int, notes: list[dict]) -> Series:
    fields = images[len(images) // 2].fields
    warnings: list[dict] = []
    slices, spacing, missing = [], 0.0, 0
    if duplicates:
        warnings.append({"code": "duplicate_files",
                         "message": f"{duplicates} kesit klasörde iki kez var; kopyalar kullanılmadı."})
    if problem is None:
        slices = [Slice(i.path, i.frame, i.position, i.along) for i in images]
        problem, spacing, missing, more = _check_stack(images)
        warnings += more
    if problem is None:
        # Slices already reported as missing by their position need no second warning about their numbers.
        warnings += [n for n in notes if not (missing and n["code"] == "number_gaps")]
    first = images[0]
    sequence_name = _text(fields.get("SequenceName")) or _text(fields.get("PulseSequenceName"))
    return Series(
        key="", description=_text(fields.get("SeriesDescription")), protocol=_text(fields.get("ProtocolName")),
        study_date=_text(fields.get("StudyDate")),
        time=_text(fields.get("AcquisitionTime")) or _text(fields.get("SeriesTime")) or _text(fields.get("ContentTime")),
        subject=first.subject, number=_whole(fields.get("SeriesNumber")),
        kind=_MR_CLASSES.get(str(fields.get("SOPClassUID", "")), "MR"),
        image_type=first.split["type"] or _texts(fields.get("ImageType")),
        scanning_sequence=_texts(fields.get("ScanningSequence")),
        sequence_variant=_texts(fields.get("SequenceVariant")), sequence_name=sequence_name,
        dimension=_text(fields.get("MRAcquisitionType")).upper(), tr=_number(fields.get("RepetitionTime")),
        te=_number(fields.get("EchoTime")), ti=_number(fields.get("InversionTime")),
        flip_angle=_number(fields.get("FlipAngle")), echo_train=_whole(fields.get("EchoTrainLength")),
        contrast_agent=_names_agent(fields), b_value=_number(fields.get("DiffusionBValue")),
        body_part=_text(fields.get("BodyPartExamined")).upper(), rows=first.rows, columns=first.columns,
        pixel_spacing=first.spacing or (0.0, 0.0), slice_spacing=spacing,
        row_direction=first.row or (1.0, 0.0, 0.0), column_direction=first.column or (0.0, 1.0, 0.0),
        missing_slices=missing, slices=tuple(slices), problem=problem, warnings=tuple(warnings),
    )


def _names_agent(fields: dict) -> bool:
    agent = _text(fields.get("ContrastBolusAgent")).lower()
    return bool(fields.get("ContrastBolusAgentSequence")) or agent not in ("", "none", "no", "n", "yok", "0", "without")


def _check_stack(images: list[_Image]) -> tuple[str | None, float, int, list[dict]]:
    """(problem, slice distance in mm, missing slices, warnings) of parallel images sorted by position."""
    if len(images) < MIN_SLICES:
        return f"Yalnızca {len(images)} kesit var (kılavuz görüntü ya da eksik seri).", 0.0, 0, []
    if len(images) * images[0].rows * images[0].columns > MAX_SERIES_VOXELS:
        return "Seri bu program için çok büyük.", 0.0, 0, []
    gaps = np.diff([i.along for i in images])
    usual = float(np.median(gaps))
    if usual * (len(images) - 1) < 50 or usual > 12:
        return "Kesitler beyni kaplamıyor ya da birbirinden çok uzak.", usual, 0, []
    steps = np.rint(gaps / usual).astype(int)
    wide = gaps > MISSING_GAP * usual
    missing = int((steps[wide] - 1).sum())
    if missing:
        share = missing / (len(images) + missing)
        if share > MAX_MISSING_SHARE or steps[wide].max() - 1 > MAX_MISSING_RUN:
            return f"Seride {missing} kesit eksik; güvenilir bir hacim kurulamıyor.", usual, missing, []
        return None, usual, missing, [{
            "code": "missing_slices",
            "message": f"Seride {missing} kesit eksik. Boşluk komşu kesitlerden tahmin edildi; "
                       "oradaki görüntü ölçüm değildir. Mümkünse seriyi yeniden dışa aktar."}]
    if np.abs(gaps - usual).max() > SPACING_TOLERANCE * usual:
        return None, usual, 0, [{
            "code": "uneven_slices",
            "message": "Kesit aralıkları eşit değil; hacim eşit aralığa yeniden örneklendi."}]
    return None, float(np.mean(gaps)), 0, []


# ---- pixels ------------------------------------------------------------------------------------------
def _decode(path: Path, rows: int, columns: int) -> tuple[np.ndarray, bool]:
    """(every frame of one file as float32 [frames, rows, columns], rescaled to real values; stored as a negative?).

    A negative (MONOCHROME1) comes back with its sign turned. The constant that makes it positive again
    must be the same for all slices, so only the caller, who has the whole volume, can add it.
    """
    try:
        ds = pydicom.dcmread(path, force=True)
        frames = _whole(ds.get("NumberOfFrames")) or 1
        if (_whole(ds.get("Rows")), _whole(ds.get("Columns"))) != (rows, columns) \
                or frames * rows * columns > MAX_SERIES_VOXELS:
            raise ValueError("size changed")
        syntax = getattr(ds.file_meta, "TransferSyntaxUID", None)
        if syntax is None:
            ds.file_meta.TransferSyntaxUID = pydicom.uid.ImplicitVRLittleEndian if ds.is_implicit_VR \
                else pydicom.uid.ExplicitVRLittleEndian
            syntax = ds.file_meta.TransferSyntaxUID
        if syntax.is_compressed and syntax != pydicom.uid.RLELossless:
            # JPEG and JPEG 2000: SimpleITK brings its own decoders, pydicom would need extra packages.
            pixels = _decode_compressed(path, frames, rows, columns)
        else:
            pixels = np.asarray(ds.pixel_array)
            pixels = pixels.reshape(frames, rows, columns).astype(np.float32)
            pixels = _rescale(ds, pixels)
        negative = ds.get("PhotometricInterpretation") == "MONOCHROME1"
        return (-pixels if negative else pixels), negative
    except PrepError:
        raise
    except Exception as exc:       # many decoders, each with its own errors; all mean "unreadable"
        logger.info("Cannot decode pixels: %s", type(exc).__name__)
        raise PrepError("pixels", "Serideki bir kesitin görüntü verisi okunamadı (bozuk ya da "
                                  "desteklenmeyen sıkıştırma).") from None


def _rescale(ds: pydicom.Dataset, pixels: np.ndarray) -> np.ndarray:
    """Stored numbers -> image values. Some scanners use another factor for every slice."""
    slope, intercept = _number(ds.get("RescaleSlope")), _number(ds.get("RescaleIntercept"))
    if slope is not None or intercept is not None:
        return pixels * np.float32(slope if slope else 1.0) + np.float32(intercept or 0.0)
    per_frame = ds.get("PerFrameFunctionalGroupsSequence") or []
    shared = _first(ds.get("SharedFunctionalGroupsSequence")) or pydicom.Dataset()
    for index in range(len(pixels)):
        own = per_frame[index] if index < len(per_frame) else pydicom.Dataset()
        found = _first(own.get("PixelValueTransformationSequence")) or _first(
            shared.get("PixelValueTransformationSequence"))
        if found:
            pixels[index] = pixels[index] * (_number(found.get("RescaleSlope")) or 1.0) + (
                _number(found.get("RescaleIntercept")) or 0.0)
    return pixels


def _decode_compressed(path: Path, frames: int, rows: int, columns: int) -> np.ndarray:
    reader = sitk.ImageFileReader()
    reader.SetImageIO("GDCMImageIO")
    reader.SetFileName(str(path))
    reader.ReadImageInformation()
    if math.prod(reader.GetSize()) != frames * rows * columns or reader.GetNumberOfComponents() != 1:
        raise ValueError("size changed")
    reader.SetOutputPixelType(sitk.sitkFloat32)
    return sitk.GetArrayFromImage(reader.Execute()).reshape(frames, rows, columns)


def middle_slice(series: Series) -> tuple[np.ndarray, tuple[float, float]]:
    """(pixels [row, column], mm between rows and columns) of the middle image, for a preview."""
    if not series.usable:
        raise PrepError("series_unusable", f"Bu seri kullanılamaz: {series.problem}")
    item = series.slices[len(series.slices) // 2]
    frames, _ = _decode(item.path, series.rows, series.columns)
    if item.frame >= len(frames):
        raise PrepError("pixels", "Çok kareli dosyada beklenen kesit yok.")
    return frames[item.frame], series.pixel_spacing


def _axes(series: Series) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unit vectors (LPS): along a row, along a column, from slice to slice."""
    row, column = np.array(series.row_direction), np.array(series.column_direction)
    row = row / np.linalg.norm(row)
    column = column - row * (row @ column)
    column = column / np.linalg.norm(column)
    return row, column, np.cross(row, column)


def grid_of(series: Series) -> tuple[tuple[int, int, int], np.ndarray]:
    """(shape, affine) load_volume gives for a complete, straight series, from the headers alone."""
    row, column, normal = _axes(series)
    between_rows, between_columns = series.pixel_spacing
    affine = np.eye(4)
    affine[:3, 0], affine[:3, 1] = row * between_columns, column * between_rows
    affine[:3, 2], affine[:3, 3] = normal * series.slice_spacing, series.slices[0].position
    return (series.columns, series.rows, series.num_slices), np.diag([-1.0, -1.0, 1.0, 1.0]) @ affine


def load_volume(series: Series) -> tuple[np.ndarray, np.ndarray]:
    """The voxels of one series and where they lie: (float32 array [column, row, slice], affine).

    The affine follows the NIfTI convention (RAS, mm). The grid is always
    regular and right-angled: missing slices are interpolated, uneven distances
    resampled, and a tilt between slices and stacking direction undone.
    """
    if not series.usable:
        raise PrepError("series_unusable", f"Bu seri kullanılamaz: {series.problem}")
    volume = np.empty((series.num_slices, series.rows, series.columns), dtype=np.float32)
    wanted: dict[Path, list[tuple[int, int]]] = {}
    for index, item in enumerate(series.slices):
        wanted.setdefault(item.path, []).append((index, item.frame))
    negatives: list[int] = []
    for path, items in wanted.items():
        pixels, negative = _decode(path, series.rows, series.columns)
        negatives += [index for index, _ in items] if negative else []
        for index, frame in items:
            if frame >= len(pixels):
                raise PrepError("pixels", "Çok kareli dosyada beklenen kesit yok.")
            volume[index] = pixels[frame]
    if not np.isfinite(volume).all():
        raise PrepError("not_finite", "Seride geçersiz (NaN ya da sonsuz) voksel değeri var.")
    if negatives:
        volume[negatives] -= volume[negatives].min()      # the brightest stored value is air, and air is 0
    volume = volume.transpose(2, 1, 0)

    row, column, normal = _axes(series)
    between_rows, between_columns = series.pixel_spacing
    positions = np.array([s.position for s in series.slices])
    along = positions @ normal
    # Where each slice starts inside its own plane, in pixels, compared to the first one.
    drift = np.stack([(positions - positions[0]) @ row / between_columns,
                      (positions - positions[0]) @ column / between_rows], axis=1)
    origin = positions[0]

    travelled = np.linalg.norm((positions[-1] - positions[0]) - normal * (along[-1] - along[0]))
    if np.degrees(np.arctan2(travelled, abs(along[-1] - along[0]))) > SHEAR_DEG:
        volume, origin = _undo_shear(volume, drift, origin, row * between_columns, column * between_rows)

    count = int(round((along[-1] - along[0]) / series.slice_spacing)) + 1
    even = along[0] + np.arange(count) * series.slice_spacing
    if count != len(along) or np.abs(even - along).max() > SPACING_TOLERANCE * series.slice_spacing:
        volume = _even_slices(volume, along, even)

    affine = np.eye(4)
    affine[:3, 0], affine[:3, 1] = row * between_columns, column * between_rows
    affine[:3, 2], affine[:3, 3] = normal * series.slice_spacing, origin
    return volume, np.diag([-1.0, -1.0, 1.0, 1.0]) @ affine


def _undo_shear(volume, drift, origin, step_x, step_y) -> tuple[np.ndarray, np.ndarray]:
    """Shift every slice inside its plane so that voxels above each other lie above each other in the head."""
    low, high = np.floor(drift.min(axis=0)).astype(int), np.ceil(drift.max(axis=0)).astype(int)
    size = np.array(volume.shape[:2]) + high - low
    if int(np.prod(size)) * volume.shape[2] > MAX_SERIES_VOXELS:
        raise PrepError("tilt", "Kesitler olağandışı kaydırılmış; hacim kurulamadı.")
    out = np.zeros((*size, volume.shape[2]), dtype=np.float32)
    for k in range(volume.shape[2]):
        out[..., k] = ndimage.affine_transform(volume[..., k], np.eye(2), offset=low - drift[k],
                                               output_shape=tuple(size), order=1, mode="constant", cval=0.0)
    return out, origin + low[0] * step_x + low[1] * step_y


def _even_slices(volume: np.ndarray, along: np.ndarray, even: np.ndarray) -> np.ndarray:
    """Linear interpolation between the slices that exist."""
    upper = np.clip(np.searchsorted(along, even), 1, len(along) - 1)
    weight = np.clip((even - along[upper - 1]) / (along[upper] - along[upper - 1]), 0, 1).astype(np.float32)
    return volume[..., upper - 1] * (1 - weight) + volume[..., upper] * weight
