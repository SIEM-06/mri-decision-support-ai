"""A case's drawing as DICOM, made from the original study the user hands over once more.

NeuraScan does not keep the original DICOM, but a DICOM SEG must name the exact images it belongs to and carry their
patient. So the user gives the study again; it lies in a temporary folder while the file is made and is deleted.

Putting a drawing on another patient's scan would be the worst mistake here. Two checks stand against it: the series
must lie exactly where the case's source scan lay, and its grey values must be the ones the case was made from.
Neither reads a name: that the uploaded study carries the right patient's name is for the user to check.
"""

from __future__ import annotations

import io
import shutil
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np

from backend.cases import CaseError, CaseNotFound, CaseStore
from backend.interop import dicom_seg, dicom_sr
from backend.preparation import prepared_of
from backend.scans import same_grid
from src.prep.dicom import Series, grid_of, scan_folder
from src.prep.pipeline import likeness, to_native

FORMATS = ("seg", "sr")
# The same scan gives 1.000 (the preparation is repeated); the rest is room for another version of the libraries.
MIN_LIKENESS = 0.98


def _on_grid(series: Series, shape: tuple[int, ...], affine: np.ndarray) -> bool:
    """Does the series have exactly these voxels, in whatever order its axes are stored?"""
    own_shape, own = grid_of(series)
    turn = nib.orientations.ornt_transform(nib.io_orientation(own), nib.io_orientation(affine))
    if np.isnan(turn).any():
        return False
    turned_shape = tuple(own_shape[int(np.flatnonzero(turn[:, 0] == axis)[0])] for axis in range(3))
    turned = own @ nib.orientations.inv_ornt_aff(turn, own_shape)
    return turned_shape == tuple(shape) and same_grid(turned, affine, shape)


def find_source(series: list[Series], preparation: dict, reference_image: Path) -> Series:
    """The series the case was measured on, or CaseError."""
    grid = preparation["native_grid"]
    placed = [s for s in series if s.usable and _on_grid(s, tuple(grid["shape"]), np.array(grid["affine"]))]
    if not placed:
        raise CaseError("Seçilen dosyalarda bu vakanın ölçüldüğü seri yok: hiçbir serinin boyutu ve konumu uymuyor. "
                        "Vakayı oluştururken kullandığın çekimi seç. (Doğru çekimi seçtiysen: kesiti eksik, eşit aralıklı "
                        "olmayan ya da eğik dizilmiş bir seride çizim özgün kesitlere birebir oturmaz; o zaman DICOM dosyası "
                        "üretilemez.)")
    alike = [likeness(s, reference_image) for s in placed]
    if max(alike) < MIN_LIKENESS:
        raise CaseError("Seçilen dosyalardaki seri aynı konumda ama görüntüsü bu vakanınki değil; başka bir hastaya ya da "
                        "başka bir sekansa ait olabilir. DICOM dosyası üretilmedi.")
    return placed[int(np.argmax(alike))]


def export_dicom(store: CaseStore, case_id: str, dicom: Path, work: Path, kind: str) -> tuple[bytes, str, str]:
    """(content, file name, media type). ``dicom``: folder with the uploaded files; ``work``: an empty folder.

    "seg" gives one DICOM file. "sr" gives a ZIP with the report *and* its SEG: a report names its segments by the
    unique number of one particular SEG file, so alone it would point at nothing.
    """
    case = store.get(case_id)
    if case is None:            # deleted while the files were arriving
        raise CaseNotFound(case_id)
    if not case.get("preparation"):
        raise CaseError("Bu vaka hazır (hizalanmış) dosyalardan açıldı. Çizimin özgün DICOM serisindeki yeri "
                        "bilinmediği için DICOM dosyası üretilemez.")
    role = case["preparation"]["reference_role"]
    mask, reference = work / "maske.nii.gz", work / "referans.nii.gz"
    case = store.snapshot(case_id, {"mask": mask, f"{role}.nii.gz": reference})
    source = find_source(scan_folder(dicom), case["preparation"], reference)
    folder = work / "seri"
    folder.mkdir()
    for number, path in enumerate(source.files, start=1):
        shutil.move(path, folder / f"{number:06d}.dcm")
    native = work / "ozgun.nii.gz"
    to_native(mask, prepared_of(case["preparation"]), native)
    seg, sr = work / "seg.dcm", work / "sr.dcm"
    dicom_seg.write(folder, native, case, seg)
    if kind == "seg":
        return seg.read_bytes(), f"neurascan-{case_id}-seg.dcm", "application/dicom"
    dicom_sr.write(folder, seg, case, sr)
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(seg, "neurascan-seg.dcm")
        archive.write(sr, "neurascan-sr.dcm")
    return packed.getvalue(), f"neurascan-{case_id}-sr.zip", "application/zip"
