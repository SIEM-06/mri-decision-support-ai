"""Read the headers of the original MR series and find out which mask slice belongs to which image."""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
from pydicom import dcmread
from pydicom.charset import python_encoding
from pydicom.dataset import FileDataset
from pydicom.errors import InvalidDicomError
from pydicom.uid import MRImageStorage

from backend.interop.common import InteropError

MAX_FILES = 5000
# As in backend/scans.py: two positions count as the same within this share of the smallest voxel side.
SAME_GRID_VOXELS = 0.1
_NEEDED = ("SOPInstanceUID", "SeriesInstanceUID", "StudyInstanceUID", "FrameOfReferenceUID", "Rows", "Columns",
           "PixelSpacing", "ImagePositionPatient", "ImageOrientationPatient")
_LPS_TO_RAS = np.diag([-1.0, -1.0, 1.0, 1.0])


def _settle(header: FileDataset) -> None:
    """Make up for two ways in which real headers trip highdicom. Changes only the copy in memory."""
    if "SliceThickness" not in header:
        header.SliceThickness = None        # "not known", as the standard writes it
    declared = header.get("SpecificCharacterSet")
    names = [declared] if isinstance(declared, str) else list(declared or [])
    if any(name and name not in python_encoding for name in names):
        # Guessing here would put a garbled patient name into the hospital's archive.
        raise InteropError("Kaynak serideki yazıların karakter kümesi tanınmıyor; hasta adı bozulabileceği için DICOM "
                           "dosyası üretilmedi.")
    if len(names) > 1 or names and names[0].startswith("ISO 2022"):
        # Scanners use "ISO 2022 IR 148" (Turkish) and the like alone or after an empty value. The same text as UTF-8.
        header.decode()
        header.SpecificCharacterSet = "ISO_IR 192"


def read_series(folder: Path, series_uid: str | None = None) -> list[FileDataset]:
    """Headers (no pixels) of the one MR series in ``folder``, in the order the slices are stacked.

    ``series_uid`` picks a series when the folder holds several. The result lives in memory only.
    """
    folder = Path(folder)
    paths = [p for p in sorted(folder.rglob("*")) if p.is_file() and not p.is_symlink()] if folder.is_dir() else []
    if len(paths) > MAX_FILES:
        raise InteropError(f"Kaynak klasörde çok fazla dosya var (en fazla {MAX_FILES}).")
    slices = []
    for path in paths:
        try:
            header = dcmread(path, stop_before_pixels=True)
        except (InvalidDicomError, OSError):
            continue
        if header.get("SOPClassUID") == MRImageStorage and series_uid in (None, header.get("SeriesInstanceUID")):
            slices.append(header)
    if not slices:
        raise InteropError("Kaynak klasörde kullanılabilir bir MR serisi bulunamadı. Çok kareli (enhanced) MR "
                           "dosyaları henüz desteklenmiyor.")
    if any(header.get(name) in (None, "") for header in slices for name in _NEEDED):
        raise InteropError("Kaynak seride konum ya da kimlik bilgisi eksik; DICOM dosyası üretilemedi.")
    for header in slices:
        _settle(header)
    if len({s.SeriesInstanceUID for s in slices}) != 1:
        raise InteropError("Kaynak klasörde birden fazla MR serisi var. Ölçümün yapıldığı seri seçilmeli.")

    first = slices[0]
    for name in ("StudyInstanceUID", "FrameOfReferenceUID", "Rows", "Columns"):
        if any(s[name].value != first[name].value for s in slices):
            raise InteropError("Kaynak serinin kesitleri birbiriyle uyumlu değil (boyut ya da konum sistemi farklı).")
    for name, tolerance in (("PixelSpacing", 1e-4), ("ImageOrientationPatient", 1e-4)):
        if any(not np.allclose(s[name].value, first[name].value, rtol=0, atol=tolerance) for s in slices):
            raise InteropError("Kaynak serinin kesitleri aynı yönde ya da aynı ölçekte değil.")
    if len({s.SOPInstanceUID for s in slices}) != len(slices):
        raise InteropError("Kaynak seride aynı kesit iki kez var.")

    return sorted(slices, key=_height)


def _height(header: FileDataset) -> float:
    """Position along the direction the slices are stacked in (mm)."""
    row, column = np.array(header.ImageOrientationPatient, dtype=float).reshape(2, 3)
    return float(np.dot(np.cross(row, column), np.array(header.ImagePositionPatient, dtype=float)))


def slice_distance(slices: list[FileDataset]) -> float:
    """Real distance between neighbouring slices (mm), from their positions.

    Not from the SpacingBetweenSlices field: in public upenn_gbm series it says 1 mm where the slices are 3 mm apart,
    and a reader that believes it builds a volume with empty slices in between.
    """
    if len(slices) == 1:
        return float(slices[0].get("SliceThickness") or 1.0)
    return (_height(slices[-1]) - _height(slices[0])) / (len(slices) - 1)


def _pixel_to_ras(header: FileDataset) -> np.ndarray:
    """4x4 matrix: (column, row, 0) of one image -> NIfTI scanner millimetres."""
    row, column = np.array(header.ImageOrientationPatient, dtype=float).reshape(2, 3)
    row_mm, column_mm = (float(v) for v in header.PixelSpacing)     # distance between rows, between columns
    matrix = np.eye(4)
    matrix[:3, 0], matrix[:3, 1], matrix[:3, 2] = row * column_mm, column * row_mm, np.cross(row, column)
    matrix[:3, 3] = np.array(header.ImagePositionPatient, dtype=float)
    return _LPS_TO_RAS @ matrix


def mask_on_series(mask: nib.Nifti1Image, slices: list[FileDataset]) -> np.ndarray:
    """The mask as (slice, row, column), slice n belonging to ``slices[n]``. Voxels are moved, never resampled.

    Every image looks up its own voxels through its own position. So the order of the files, the direction the NIfTI
    is stored in and an oblique scan need no special case, and a mask that lies elsewhere is refused.
    """
    data = np.asarray(mask.dataobj)
    if data.ndim == 4 and data.shape[3] == 1:
        data = data[..., 0]
    if data.ndim != 3 or not np.isfinite(mask.affine).all() or abs(np.linalg.det(mask.affine)) < 1e-9:
        raise InteropError("Maske dosyası geçerli bir hacim değil.")
    if not np.isin(data, (0, 1, 2, 3, 4)).all():
        raise InteropError("Maskede yalnızca 0, 1, 2 ve 4 değerleri olabilir.")
    data = data.astype(np.uint8)
    data[data == 3] = 4         # newer BraTS releases call enhancing tumour 3

    wrong = InteropError("Maske, kaynak serinin ızgarasında değil (boyut ya da konum farklı); DICOM dosyası üretilmedi.")
    rows, columns = int(slices[0].Rows), int(slices[0].Columns)
    to_voxel = np.linalg.inv(mask.affine)
    sides = nib.affines.voxel_sizes(mask.affine)
    corners = np.array([[c, r, 0, 1] for c in (0, columns - 1) for r in (0, rows - 1)], dtype=float).T
    grid = np.stack(np.meshgrid(np.arange(columns), np.arange(rows), indexing="xy"), axis=-1)      # [row, column] -> (c, r)
    result, used = np.zeros((len(slices), rows, columns), np.uint8), set()
    for n, header in enumerate(slices):
        voxel = to_voxel @ _pixel_to_ras(header)
        steps = np.rint(voxel[:3, :2])
        start = np.rint(voxel[:3, 3])
        # One step along a row or column of the image must be one voxel along one axis of the mask.
        if not (np.abs(steps).sum(axis=0) == 1).all() or (np.abs(steps).sum(axis=1) > 1).any():
            raise wrong
        exact = np.vstack([np.column_stack([steps, np.zeros(3), start]), [0, 0, 0, 1]])
        apart = np.linalg.norm((mask.affine @ (exact - voxel) @ corners)[:3], axis=0).max()
        if apart > SAME_GRID_VOXELS * sides.min():
            raise wrong
        index = (grid @ steps.T + start).astype(int)
        if (index < 0).any() or (index >= data.shape).any():
            raise wrong
        result[n] = data[index[..., 0], index[..., 1], index[..., 2]]
        used.add(int(start[int(np.flatnonzero(np.abs(steps).sum(axis=1) == 0)[0])]))
    # Every mask voxel must have found exactly one image pixel.
    if len(used) != len(slices) or result.size != data.size:
        raise wrong
    return result
