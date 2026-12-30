"""The tumour mask as a DICOM Segmentation object that belongs to the original MR series.

Codes, looked up in DICOM PS3.16: category 49755003 (CID 7150); oedema 79654002, necrosis 6574001 and enhancing lesion
NCIt C113842 (CID 7159 -> 7168 -> 7169); algorithm family 123110 (CID 7162).

Privacy: a DICOM object must carry the patient's identity from its source, or the archive cannot file it. So this file
is written only when the user asks for it, only to the place they chose, and nothing is cached here.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable
from pathlib import Path

import highdicom as hd
import nibabel as nib
import numpy as np
from pydicom.dataset import Dataset
from pydicom.sr.coding import Code
from pydicom.valuerep import DSfloat

from backend import __version__
from backend.effective import measurement_source
from backend.interop.common import (
    InteropError, drawing_revision, is_demo_model, measured, model_sha256, review_state,
)
from backend.interop.dicom_series import mask_on_series, read_series, slice_distance
from src.patience import patiently

MANUFACTURER = "NeuraScan"
AI_FAMILY = Code("123110", "DCM", "Artificial Intelligence")
CATEGORY = Code("49755003", "SCT", "Morphologically Abnormal Structure")
# mask label -> (segment number, name, code, colour as on the screen). English: these names are read in any hospital.
SEGMENTS = {
    1: (1, "Necrotic core", Code("6574001", "SCT", "Necrosis"), "#378ADD"),
    2: (2, "Edema / non-enhancing tumor", Code("79654002", "SCT", "Edema"), "#EF9F27"),
    4: (3, "Enhancing tumor", Code("C113842", "NCIt", "Enhancing Lesion"), "#E24B4A"),
}


def kind_of_result(case: dict) -> str:
    """First word(s) of the descriptions, so a test file is recognised in a list of series."""
    return "SAMPLE DATA" if case.get("sample") else "DEMO MODEL" if is_demo_model(case) else "Research use"


def algorithm_parameters(case: dict) -> dict[str, str]:
    """How this mask came about, as text for the Algorithm Parameters field."""
    review, state = case.get("review") or {}, review_state(case)
    verdict = {"ok": "acceptable", "partial": "partly acceptable", "wrong": "wrong"}.get(review.get("verdict"), "unknown")
    judged = {"none": "not reviewed", "current": f"{verdict} (this mask)",
              "stale": f"OUTDATED: {verdict}, given for another version of the mask"}[state]
    return {
        "case": case["id"],         # date + random characters, nothing about the patient
        "model_sha256": model_sha256(case) or "not recorded",
        "app_version": str((case.get("provenance") or {}).get("app_version") or "not recorded"),
        "demo_model": "yes" if is_demo_model(case) else "no",
        "sample_data": "yes" if case.get("sample") else "no",
        "mask": f"corrected by a reader, revision {drawing_revision(case)}"
                if measurement_source(case) == "corrected" else "drawn by the model, not edited",
        "reader_review": judged,
    }


def save_new(out_path: Path, source_dir: Path, save: Callable[[Path], None]) -> Path:
    """Write next to the target and rename, so a failure never leaves half a file with patient data behind."""
    out_path = Path(out_path)
    if out_path.resolve().is_relative_to(Path(source_dir).resolve()):
        raise InteropError("Çıktı, özgün çekimin klasörüne yazılamaz. Başka bir klasör seç.")
    handle, name = tempfile.mkstemp(dir=out_path.parent, prefix=".yeni-", suffix=".dcm")
    os.close(handle)
    partial = Path(name)
    try:
        save(partial)
        patiently(partial.replace, out_path)
    finally:
        partial.unlink(missing_ok=True)
    return out_path


def build(slices: list[Dataset], labels: np.ndarray, case: dict) -> hd.seg.Segmentation:
    """The SEG object for ``labels`` (slice, row, column), slice n belonging to ``slices[n]``."""
    algorithm = hd.AlgorithmIdentificationSequence(
        name="NeuraScan", family=AI_FAMILY,
        # A SHA-256 has 64 characters, exactly what this field may hold.
        version=model_sha256(case) or "not recorded", source=MANUFACTURER, parameters=algorithm_parameters(case),
    )
    corrected = measurement_source(case) == "corrected"
    kind = hd.seg.SegmentAlgorithmTypeValues.SEMIAUTOMATIC if corrected else hd.seg.SegmentAlgorithmTypeValues.AUTOMATIC
    descriptions = [
        hd.seg.SegmentDescription(
            segment_number=number, segment_label=label, segmented_property_category=CATEGORY,
            segmented_property_type=code, algorithm_type=kind, algorithm_identification=algorithm,
            tracking_uid=hd.UID(), tracking_id=f"NeuraScan {label}", display_color=hd.color.CIELabColor.from_string(colour),
        ) for number, label, code, colour in SEGMENTS.values()
    ]
    masks = np.stack([labels == value for value in SEGMENTS], axis=-1).astype(np.uint8)
    seg = hd.seg.Segmentation(
        source_images=slices, pixel_array=masks, segmentation_type=hd.seg.SegmentationTypeValues.BINARY,
        segment_descriptions=descriptions,
        # New UIDs for every export: two files made at different times are different objects.
        series_instance_uid=hd.UID(), series_number=9001, sop_instance_uid=hd.UID(), instance_number=1,
        manufacturer=MANUFACTURER, manufacturer_model_name="NeuraScan", software_versions=__version__,
        device_serial_number=f"software-{__version__}",
        content_label="SEGMENTATION",
        content_description=f"{kind_of_result(case)}: {'corrected' if corrected else 'unedited'} brain tumour mask, unsigned",
        series_description=f"NeuraScan tumour mask ({kind_of_result(case)}, unsigned)",
    )
    # highdicom copies this field from the source images, also when it is given another value.
    seg.SharedFunctionalGroupsSequence[0].PixelMeasuresSequence[0].SpacingBetweenSlices = DSfloat(
        slice_distance(slices), auto_format=True)
    return seg


def write(source_series_dir: Path, mask_nifti: Path, case: dict, out_path: Path, *,
          series_uid: str | None = None) -> dict:
    """Write the mask of a finished case as DICOM SEG. Call only when the user asks for this file.

    Args:
        source_series_dir: folder with the original MR series (single-frame files).
        mask_nifti: BraTS labels (0, 1, 2, 4) on that series' own grid, i.e. the output of ``to_native`` for the mask
            that counts now (the correction if there is one).
        case: the case dict; says who drew the mask and with which model.
        out_path: the file to write; not inside ``source_series_dir``.
        series_uid: which series to use when the folder holds several.

    Returns {"path", "sop_instance_uid", "series_instance_uid", "source_series_uid", "volumes_cm3": {1, 2, 4}}.
    The volumes are counted on the coarser original grid, so they differ a little from the case's own numbers.
    """
    measured(case)
    slices = read_series(source_series_dir, series_uid)
    labels = mask_on_series(nib.load(mask_nifti, mmap=False), slices)
    if not labels.any():
        raise InteropError("Maskede işaretli bölge yok; boş bir DICOM SEG dosyası üretilmez.")
    seg = build(slices, labels, case)
    path = save_new(out_path, source_series_dir, seg.save_as)
    voxel_cm3 = float(np.prod(nib.affines.voxel_sizes(nib.load(mask_nifti).affine))) / 1000.0
    return {
        "path": path, "sop_instance_uid": str(seg.SOPInstanceUID), "series_instance_uid": str(seg.SeriesInstanceUID),
        "source_series_uid": str(slices[0].SeriesInstanceUID),
        "volumes_cm3": {value: float(np.count_nonzero(labels == value)) * voxel_cm3 for value in SEGMENTS},
    }
