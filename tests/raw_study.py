"""A synthetic hospital study: four DICOM series of one made-up head, full of planted identity strings."""

import zipfile

import nibabel as nib
import numpy as np
from pydicom.uid import generate_uid

from src.prep import pipeline
from src.prep.pipeline import to_sitk
from tests.test_prep_dicom import write_slice
from tests.test_prep_pipeline import world

NAME, HOSPITAL, NOTE, BIRTH = "SAKLIOGLU", "UYDURMA HASTANESI", "Dr.BILINMEZ", "19610317"
TIMING = {
    "flair": dict(RepetitionTime=9000, EchoTime=120, InversionTime=2500),
    "t1": dict(RepetitionTime=500, EchoTime=10),
    "t1ce": dict(RepetitionTime=500, EchoTime=10, ContrastBolusAgent=f"GADO {NOTE}"),
    "t2": dict(RepetitionTime=4000, EchoTime=90),
}


def heads(seed=1):
    """{sequence: voxels}, all on one grid, and that grid's affine."""
    t1, affine, _ = world(1, seed)
    t2, _, _ = world(2, seed)
    return {"flair": t2 * 0.7 + t1 * 0.2, "t1": t1 * 0.8 + 20, "t1ce": t1 + 40 * (t2 > 500), "t2": t2}, affine


def write_study(folder, seed=1, date="20260105", sequences=tuple(TIMING), step=1):
    """Write the series into ``folder``; returns the UIDs used. ``step`` 2 leaves out every other slice."""
    folder.mkdir(parents=True, exist_ok=True)
    volumes, _ = heads(seed)
    study, frame = generate_uid(), generate_uid()
    uids = [study, frame]
    for number, role in enumerate(sequences, start=1):
        series = generate_uid()
        uids.append(series)
        volume = np.clip(volumes[role], 0, 60000)
        for k in range(0, volume.shape[2], step):
            ds_fields = dict(
                InstanceNumber=k + 1, SeriesNumber=number, StudyInstanceUID=study, FrameOfReferenceUID=frame,
                StudyDate=date, StudyTime="101010", StudyID="", AccessionNumber=f"ACC{NAME}", PatientName=f"{NAME}^AYSE",
                PatientID=f"TC-{NAME}", PatientBirthDate=BIRTH, PatientSex="F", InstitutionName=HOSPITAL,
                ReferringPhysicianName=NOTE, OperatorsName=NOTE, Manufacturer="Test", PositionReferenceIndicator="",
                SeriesDescription=f"{role} {NAME}", ProtocolName=f"beyin {NOTE}", ImageComments=f"{NAME} {HOSPITAL}",
                ImageType=["ORIGINAL", "PRIMARY", "M"], ScanningSequence="SE", SequenceVariant="NONE", ScanOptions="",
                MRAcquisitionType="2D", EchoTrainLength=1, SliceThickness=2.0 * step, **TIMING[role])
            write_slice(folder / f"{NAME}_{role}_{k:03d}", volume[:, :, k].T, (-95, -95, -95 + 2 * k), spacing=(2, 2),
                        series=series, **ds_fields)
    return uids


def zipped(folder, path):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for file in sorted(folder.iterdir()):
            archive.write(file, f"{NAME} AYSE/{file.name}")
    return path


def use_true_brain(monkeypatch):
    """The brain finder answers with the true ellipsoid (the network itself is tested elsewhere)."""
    _, affine, inside = world(1)
    monkeypatch.setattr(pipeline, "find_brain", lambda image: to_sitk(inside.astype(np.float32), affine))


def use_known_model(monkeypatch, cases_module):
    """A "model" that marks a box around a fixed point of the head, whatever the grid."""
    def predict(checkpoint, images, out, progress=None):
        for stage in ("prepare", "model"):
            progress(stage)
        reference = nib.load(next(p for p in images if p))
        labels = np.zeros(reference.shape, np.uint8)
        # Scanner mm (RAS) of the middle of the marked box.
        i, j, k = np.rint(np.linalg.inv(reference.affine) @ [25, 10, 5, 1])[:3].astype(int)
        labels[i - 12:i + 12, j - 10:j + 10, k - 8:k + 8] = 2
        labels[i - 6:i + 6, j - 5:j + 5, k - 4:k + 4] = 4
        nib.save(nib.Nifti1Image(labels, reference.affine), out)
        return {"modalities": [m for m, p in zip(("flair", "t1", "t1ce", "t2"), images) if p],
                "postprocess": {"min_component_voxels": 0, "et_min_voxels": 0}}

    monkeypatch.setattr(cases_module, "predict_case", predict)
