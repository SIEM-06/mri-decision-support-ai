"""The volumes of a case as a DICOM Structured Report (TID 1500), pointing at the segments of a DICOM SEG.

Codes chosen here, looked up in DICOM PS3.16 or at loinc.org: Volume 118565006 (CID 7472), Imaging Measurement Report
126000 (CID 7021), LOINC 24590-2 "MR Brain", UCUM cm3, and the segment types of dicom_seg.py. The codes of the template's
own headings come from highdicom. Whole tumour and tumour core have no verified code, so they are named in text.

Privacy: as for the SEG, the file carries the patient's identity and is written only when the user asks for it.
"""

from __future__ import annotations

from pathlib import Path

import highdicom as hd
from highdicom import sr
from pydicom.sr.coding import Code

from backend import __version__
from backend.interop.common import InteropError, measured, model_sha256, tissue_volumes
from backend.interop.dicom_seg import (
    AI_FAMILY, CATEGORY, MANUFACTURER, SEGMENTS, algorithm_parameters, kind_of_result, save_new,
)
from backend.interop.dicom_series import read_series

_VOLUME = Code("118565006", "SCT", "Volume")
_CM3 = Code("cm3", "UCUM", "cubic centimeter")
_TITLE = Code("126000", "DCM", "Imaging Measurement Report")
_BRAIN_MR = Code("24590-2", "LN", "MR Brain")
_COMPOSITES = {"WT": "Whole tumor (necrotic core + edema + enhancing)", "TC": "Tumor core (necrotic core + enhancing)"}


def write(source_series_dir: Path, seg_path: Path, case: dict, out_path: Path) -> dict:
    """Write the volumes of a finished case. ``seg_path`` is the file dicom_seg.write made for the same case.

    The volumes are the ones on the screen and in the PDF (1 mm grid), not a recount of the SEG's coarser voxels.
    Returns {"path", "sop_instance_uid"}.
    """
    analysis = measured(case)
    seg = hd.seg.segread(seg_path)
    referenced = seg.ReferencedSeriesSequence[0].SeriesInstanceUID
    slices = read_series(source_series_dir, referenced)
    algorithm = seg.SegmentSequence[0].SegmentationAlgorithmIdentificationSequence[0]
    parameters = algorithm_parameters(case)
    if algorithm.AlgorithmParameters != hd.AlgorithmIdentificationSequence(
            "NeuraScan", AI_FAMILY, "x", parameters=parameters)[0].AlgorithmParameters:
        raise InteropError("DICOM SEG dosyası bu vakanın şu anki çizimine ait değil. Önce onu yeniden üret.")

    def volume(value: float) -> list[sr.Measurement]:
        return [sr.Measurement(name=_VOLUME, value=round(value, 3), unit=_CM3)]

    def algorithm_id() -> sr.AlgorithmIdentification:
        return sr.AlgorithmIdentification(name="NeuraScan", version=model_sha256(case) or "not recorded",
                                          parameters=[f"{key}: {text}" for key, text in parameters.items()])

    drawn = {int(frame.SegmentIdentificationSequence[0].ReferencedSegmentNumber)
             for frame in seg.PerFrameFunctionalGroupsSequence}
    groups = []
    volumes = tissue_volumes(analysis)
    for value, (number, label, code, _) in SEGMENTS.items():
        shared = dict(finding_type=code, finding_category=CATEGORY, algorithm_id=algorithm_id(),
                      measurements=volume(volumes[value]))
        description = seg.get_segment_description(number)
        tracking = sr.TrackingIdentifier(uid=description.tracking_uid, identifier=description.tracking_id)
        if number in drawn:
            groups.append(sr.VolumetricROIMeasurementsAndQualitativeEvaluations(
                tracking_identifier=tracking,
                referenced_segment=sr.ReferencedSegment.from_segmentation(seg, segment_number=number), **shared))
        else:       # nothing to point at: a volume of 0, or too small to survive on the original grid
            groups.append(sr.MeasurementsAndQualitativeEvaluations(tracking_identifier=tracking, **shared))
    for region, label in _COMPOSITES.items():
        groups.append(sr.MeasurementsAndQualitativeEvaluations(
            tracking_identifier=sr.TrackingIdentifier(uid=hd.UID(), identifier=label),
            algorithm_id=algorithm_id(), measurements=volume(analysis["volumes_cm3"][region])))

    device = sr.ObserverContext(
        observer_type=Code("121007", "DCM", "Device"),
        observer_identifying_attributes=sr.DeviceObserverIdentifyingAttributes(
            uid=hd.UID(), name="NeuraScan", manufacturer_name=MANUFACTURER, model_name="NeuraScan"))
    report = sr.MeasurementReport(
        observation_context=sr.ObservationContext(observer_device_context=device),
        procedure_reported=_BRAIN_MR, imaging_measurements=groups, title=_TITLE)
    document = sr.Comprehensive3DSR(
        evidence=[*slices, seg], content=report[0],
        series_instance_uid=hd.UID(), series_number=9002, sop_instance_uid=hd.UID(), instance_number=1,
        manufacturer=MANUFACTURER, manufacturer_model_name="NeuraScan", software_versions=__version__,
        series_description=f"NeuraScan volumes ({kind_of_result(case)}, unsigned)",
        # Nobody signed this: the hospital's own system is the place for that.
        is_complete=False, is_final=False, is_verified=False,
    )
    path = save_new(out_path, source_series_dir, document.save_as)
    return {"path": path, "sop_instance_uid": str(document.SOPInstanceUID)}
