"""DICOM SEG and SR: voxel-exact, on the right images, and honest about where the mask came from.

The series are made here, so every position is known. SimpleITK (not our own geometry code) turns them into the NIfTI
grid the mask lies on, as the preparation step does.
"""

import os
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

hd = pytest.importorskip("highdicom")
sitk = pytest.importorskip("SimpleITK")
import pydicom  # noqa: E402
from pydicom.dataset import FileMetaDataset  # noqa: E402
from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid  # noqa: E402

from backend.interop import dicom_seg, dicom_sr  # noqa: E402
from backend.interop.common import InteropError  # noqa: E402
from tests.test_interop_fhir import REVIEW, SHA, corrected, make_case  # noqa: E402

ROWS, COLUMNS, SLICES = 20, 26, 9
SPACING, GAP = (0.9, 0.7), 3.0      # mm between rows, between columns; between slices
NAME = "YILMAZ^AYŞE"


def _turn(*degrees):
    """Row and column direction after turning the head around x, y and z."""
    a, b, c = np.radians(degrees)
    x = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    y = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    z = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return (z @ y @ x)[:, :2].T


ORIENTATIONS = {
    "axial": np.array([[1.0, 0, 0], [0, 1, 0]]),
    "head first": np.array([[1.0, 0, 0], [0, -1, 0]]),          # the slice normal points to the feet
    "sagittal": np.array([[0, 1.0, 0], [0, 0, -1]]),
    "coronal": np.array([[1.0, 0, 0], [0, 0, -1]]),
    "oblique": _turn(17, -11, 8),
    "oblique, mirrored": _turn(17, -11, 8) * [[1], [-1]],
}


def make_series(folder, orientation, reverse=False, skip=(), charset="ISO_IR 148"):
    """Write a series; returns {SOPInstanceUID: slice number along the normal}. File names are in random order."""
    folder.mkdir(exist_ok=True)
    row, column = orientation
    normal = np.cross(row, column)
    study, series, frame = generate_uid(), generate_uid(), generate_uid()
    names = np.random.default_rng(3).permutation(SLICES)
    where = {}
    for n in range(SLICES):
        if n in skip:
            continue
        ds = pydicom.Dataset()
        ds.file_meta = FileMetaDataset()
        ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds.SpecificCharacterSet = charset
        ds.SOPClassUID, ds.SOPInstanceUID = MRImageStorage, generate_uid()
        ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.FrameOfReferenceUID = study, series, frame
        ds.PatientName, ds.PatientID, ds.PatientBirthDate, ds.PatientSex = NAME, "12345", "19700101", "F"
        ds.StudyDate, ds.StudyTime, ds.StudyID, ds.AccessionNumber = "20260105", "101010", "7", "A1"
        ds.ReferringPhysicianName, ds.Modality, ds.Manufacturer = "", "MR", "Test"
        ds.SeriesNumber, ds.InstanceNumber = 3, SLICES - n if reverse else n + 1
        ds.ImageType = ["ORIGINAL", "PRIMARY", "M"]
        ds.ScanningSequence, ds.SequenceVariant, ds.ScanOptions, ds.MRAcquisitionType = "SE", "NONE", "", "2D"
        ds.EchoTime, ds.RepetitionTime, ds.EchoTrainLength = 90, 9000, 1
        ds.PositionReferenceIndicator, ds.SliceThickness = "", GAP
        ds.SpacingBetweenSlices = 1         # wrong on purpose, as in some real series
        ds.PixelSpacing = list(SPACING)
        # Written with the 16 characters a DICOM number may have, like a scanner does.
        ds.ImageOrientationPatient = [pydicom.valuerep.DSfloat(float(v), auto_format=True) for v in (*row, *column)]
        ds.ImagePositionPatient = [pydicom.valuerep.DSfloat(float(v), auto_format=True)
                                   for v in np.array([-31.5, 12.25, 40.0]) + n * GAP * normal]
        ds.Rows, ds.Columns, ds.SamplesPerPixel, ds.PhotometricInterpretation = ROWS, COLUMNS, 1, "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
        ds.PixelData = np.full((ROWS, COLUMNS), n, np.uint16).tobytes()
        ds.save_as(folder / f"IM{names[n]:03d}", enforce_file_format=True)
        where[ds.SOPInstanceUID] = n
    return where


def make_labels(seed=0):
    """(slice, row, column) labels without any symmetry; slice 0 stays empty, so an empty image is covered too."""
    labels = np.random.default_rng(seed).choice([0, 1, 2, 4], (SLICES, ROWS, COLUMNS), p=[.7, .1, .1, .1])
    labels[0] = 0
    return labels.astype(np.uint8)


def save_mask(folder, labels, where, out, flip=False):
    """Save ``labels`` (slice number along the normal, row, column) as NIfTI on the grid SimpleITK gives the series."""
    reader = sitk.ImageSeriesReader()
    files = reader.GetGDCMSeriesFileNames(str(folder))
    reader.SetFileNames(files)
    volume = reader.Execute()
    order = [where[pydicom.dcmread(f, stop_before_pixels=True).SOPInstanceUID] for f in files]
    mask = sitk.GetImageFromArray(labels[order])
    mask.CopyInformation(volume)
    sitk.WriteImage(mask, str(out))
    if flip:        # the same mask stored in another axis order and direction
        image = nib.load(out)
        turn = nib.orientations.axcodes2ornt("SAL")
        turned = image.as_reoriented(nib.orientations.ornt_transform(nib.io_orientation(image.affine), turn))
        nib.save(turned, out)
    return out


def read_labels(path, where):
    """Labels per source slice, through the frame references of the file only (no geometry involved)."""
    seg = pydicom.dcmread(path)
    pixels = seg.pixel_array.reshape(-1, seg.Rows, seg.Columns)
    values = {number: label for label, (number, *_) in dicom_seg.SEGMENTS.items()}
    result = np.zeros((SLICES, ROWS, COLUMNS), np.uint8)
    for frame, info in zip(pixels, seg.PerFrameFunctionalGroupsSequence, strict=True):
        source = info.DerivationImageSequence[0].SourceImageSequence[0].ReferencedSOPInstanceUID
        number = info.SegmentIdentificationSequence[0].ReferencedSegmentNumber
        target = result[where[source]]
        assert not (target[frame > 0]).any()
        target[frame > 0] = values[number]
    return result


def check_positions(seg_path, mask_path):
    """highdicom's volume of the SEG: every marked voxel, looked up in the NIfTI through scanner millimetres."""
    volume = hd.seg.segread(seg_path).get_volume(combine_segments=True)
    points = np.argwhere(volume.array)
    millimetres = nib.affines.apply_affine(np.diag([-1, -1, 1, 1]) @ volume.affine, points)
    image = nib.load(mask_path)
    # Same voxel size, so no empty slices were put in between (the marked slices need not span the whole mask).
    assert np.allclose(sorted(volume.spacing), sorted(nib.affines.voxel_sizes(image.affine)), rtol=1e-4)
    voxels = nib.affines.apply_affine(np.linalg.inv(image.affine), millimetres)
    assert np.abs(voxels - np.rint(voxels)).max() < 0.02
    labels = np.asarray(image.dataobj)
    assert np.array_equal(labels[tuple(np.rint(voxels).astype(int).T)],
                          np.array([0, 1, 2, 4])[volume.array[tuple(points.T)]])
    assert len(points) == np.count_nonzero(labels)


@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("name", ORIENTATIONS)
def test_every_voxel_comes_back(tmp_path, name, reverse, flip):
    where = make_series(tmp_path / "source", ORIENTATIONS[name], reverse)
    labels = make_labels()
    mask = save_mask(tmp_path / "source", labels, where, tmp_path / "mask.nii.gz", flip)
    result = dicom_seg.write(tmp_path / "source", mask, make_case(), tmp_path / "seg.dcm")

    # 1. By reference: each frame names the image it belongs to.
    assert np.array_equal(read_labels(tmp_path / "seg.dcm", where), labels)

    # 2. By position, as a viewer does it.
    check_positions(tmp_path / "seg.dcm", mask)

    voxel_cm3 = SPACING[0] * SPACING[1] * GAP / 1000
    for value, volume_cm3 in result["volumes_cm3"].items():
        assert volume_cm3 == pytest.approx(np.count_nonzero(labels == value) * voxel_cm3, rel=1e-4)


@pytest.fixture
def series(tmp_path):
    where = make_series(tmp_path / "source", ORIENTATIONS["oblique"])
    mask = save_mask(tmp_path / "source", make_labels(), where, tmp_path / "mask.nii.gz")
    return tmp_path / "source", mask, where


@pytest.mark.parametrize("charset", ["ISO_IR 148", "ISO_IR 192"])
def test_identity_and_references_come_from_the_source(tmp_path, charset):
    where = make_series(tmp_path / "source", ORIENTATIONS["oblique"], charset=charset)
    mask = save_mask(tmp_path / "source", make_labels(), where, tmp_path / "mask.nii.gz")
    dicom_seg.write(tmp_path / "source", mask, make_case(), tmp_path / "seg.dcm")
    dicom_sr.write(tmp_path / "source", tmp_path / "seg.dcm", make_case(), tmp_path / "sr.dcm")
    source = pydicom.dcmread(next((tmp_path / "source").iterdir()))
    for file in ("seg.dcm", "sr.dcm"):
        made = pydicom.dcmread(tmp_path / file)
        assert str(made.PatientName) == NAME, "Turkish letters must survive"
        for field in ("PatientID", "PatientBirthDate", "StudyInstanceUID", "AccessionNumber", "StudyDate"):
            assert made[field].value == source[field].value
        assert made.SeriesInstanceUID != source.SeriesInstanceUID
    seg = pydicom.dcmread(tmp_path / "seg.dcm")
    assert seg.FrameOfReferenceUID == source.FrameOfReferenceUID
    assert seg.ReferencedSeriesSequence[0].SeriesInstanceUID == source.SeriesInstanceUID
    listed = {i.ReferencedSOPInstanceUID for i in seg.ReferencedSeriesSequence[0].ReferencedInstanceSequence}
    assert listed == set(where)


def test_segments_say_what_they_are_and_who_drew_them(series, tmp_path):
    source, mask, _ = series
    for case, kind in ((make_case(), "AUTOMATIC"), (corrected(make_case(review=REVIEW)), "SEMIAUTOMATIC")):
        dicom_seg.write(source, mask, case, tmp_path / "seg.dcm")
        segments = pydicom.dcmread(tmp_path / "seg.dcm").SegmentSequence
        assert [s.SegmentLabel for s in segments] == ["Necrotic core", "Edema / non-enhancing tumor", "Enhancing tumor"]
        assert {s.SegmentAlgorithmType for s in segments} == {kind}
        algorithm = segments[0].SegmentationAlgorithmIdentificationSequence[0]
        assert algorithm.AlgorithmVersion == SHA
    assert "OUTDATED" in algorithm.AlgorithmParameters and "revision 1" in algorithm.AlgorithmParameters


def test_a_missing_tissue_keeps_its_segment(series, tmp_path):
    source, mask, where = series
    labels = make_labels()
    labels[labels == 4] = 0
    save_mask(source, labels, where, mask)
    dicom_seg.write(source, mask, make_case(), tmp_path / "seg.dcm")
    assert len(pydicom.dcmread(tmp_path / "seg.dcm").SegmentSequence) == 3
    assert np.array_equal(read_labels(tmp_path / "seg.dcm", where), labels)
    dicom_sr.write(source, tmp_path / "seg.dcm", make_case(), tmp_path / "sr.dcm")


def test_sample_and_demo_files_are_marked(series, tmp_path):
    source, mask, _ = series
    for case, word in ((make_case(sample=True), "SAMPLE DATA"),
                       (make_case(model={"is_demo": True, "sha256": SHA}), "DEMO MODEL")):
        dicom_seg.write(source, mask, case, tmp_path / "seg.dcm")
        dicom_sr.write(source, tmp_path / "seg.dcm", case, tmp_path / "sr.dcm")
        for file in ("seg.dcm", "sr.dcm"):
            assert word in pydicom.dcmread(tmp_path / file).SeriesDescription


def _refused(tmp_path, *arguments, **options):
    before = sorted(tmp_path.rglob("*"))
    with pytest.raises(InteropError) as error:
        dicom_seg.write(*arguments, **options)
    assert sorted(tmp_path.rglob("*")) == before, "nothing may be left behind"
    assert "YILMAZ" not in str(error.value) and "12345" not in str(error.value)


def test_a_mask_from_another_grid_is_refused(series, tmp_path):
    source, mask, where = series
    out = tmp_path / "seg.dcm"
    image = nib.load(mask)
    data = np.asarray(image.dataobj)
    moved, turned = image.affine.copy(), image.affine.copy()
    moved[0, 3] += 0.5
    turned[:3, :3] = turned[:3, :3] @ np.diag([1.02, 1, 1])
    for changed in (nib.Nifti1Image(data, moved), nib.Nifti1Image(data, turned),
                    nib.Nifti1Image(data[:-1], image.affine), nib.Nifti1Image(data[..., :-1], image.affine),
                    nib.Nifti1Image(np.pad(data, ((0, 0), (0, 0), (0, 1))), image.affine),
                    nib.Nifti1Image(np.where(data == 4, 7, data).astype(np.uint8), image.affine),
                    nib.Nifti1Image(np.zeros_like(data), image.affine)):
        nib.save(changed, mask)
        _refused(tmp_path, source, mask, make_case(), out)


def test_unusable_sources_are_refused(series, tmp_path):
    source, mask, _ = series
    out = tmp_path / "seg.dcm"
    _refused(tmp_path, source, mask, make_case(status="failed", analysis=None), out)
    _refused(tmp_path, source, mask, make_case(), source / "seg.dcm")
    _refused(tmp_path, tmp_path / "missing", mask, make_case(), out)
    wanted = pydicom.dcmread(next(source.iterdir())).SeriesInstanceUID
    make_series(tmp_path / "other", ORIENTATIONS["axial"])
    for n, path in enumerate((tmp_path / "other").iterdir()):
        path.rename(source / f"other-{n}")
    (source / "notes.txt").write_text("not DICOM")
    _refused(tmp_path, source, mask, make_case(), out)      # two series: which one is meant?
    dicom_seg.write(source, mask, make_case(), out, series_uid=wanted)
    assert out.is_file()


def test_a_missing_slice_is_refused(series, tmp_path):
    source, mask, _ = series
    sorted(source.iterdir())[4].unlink()
    _refused(tmp_path, source, mask, make_case(), tmp_path / "seg.dcm")


def test_real_public_series(tmp_path):
    """Set NEURASCAN_TEST_DICOM to one folder per real series, e.g. upenn_gbm from the NCI Imaging Data Commons."""
    if not os.environ.get("NEURASCAN_TEST_DICOM"):
        pytest.skip("NEURASCAN_TEST_DICOM is not set")
    folders = [f for f in sorted(Path(os.environ["NEURASCAN_TEST_DICOM"]).iterdir()) if f.is_dir()]
    assert folders
    for folder in folders:
        reader = sitk.ImageSeriesReader()
        files = reader.GetGDCMSeriesFileNames(str(folder))
        reader.SetFileNames(files)
        volume = reader.Execute()
        depth, height, width = shape = volume.GetSize()[::-1]
        # Made-up nested ellipsoids, off centre in every direction, plus loose voxels in the corners.
        z, y, x = np.ogrid[:depth, :height, :width]
        distance = ((z / depth - .6) / .2) ** 2 + ((y / height - .4) / .15) ** 2 + ((x / width - .3) / .1) ** 2
        labels = np.select([distance < .2, distance < .5, distance < 1], [1, 4, 2], 0).astype(np.uint8)
        labels[0, 0, 0], labels[-1, -1, 0], labels[0, -1, -1] = 1, 2, 4
        mask = sitk.GetImageFromArray(labels)
        mask.CopyInformation(volume)
        out = Path(os.environ.get("NEURASCAN_TEST_OUT") or tmp_path) / folder.name[-8:]
        out.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(mask, str(out / "mask.nii.gz"))
        case = make_case(sample=True)
        dicom_seg.write(folder, out / "mask.nii.gz", case, out / "seg.dcm")
        dicom_sr.write(folder, out / "seg.dcm", case, out / "sr.dcm")

        order = {pydicom.dcmread(f, stop_before_pixels=True).SOPInstanceUID: n for n, f in enumerate(files)}
        seg = pydicom.dcmread(out / "seg.dcm")
        values = {number: label for label, (number, *_) in dicom_seg.SEGMENTS.items()}
        back = np.zeros(shape, np.uint8)
        for frame, info in zip(seg.pixel_array, seg.PerFrameFunctionalGroupsSequence, strict=True):
            source = order[info.DerivationImageSequence[0].SourceImageSequence[0].ReferencedSOPInstanceUID]
            back[source][frame > 0] = values[info.SegmentIdentificationSequence[0].ReferencedSegmentNumber]
            # The frame's own position is that of the image it names.
            assert np.allclose(info.PlanePositionSequence[0].ImagePositionPatient,
                               volume.TransformIndexToPhysicalPoint((0, 0, source)), atol=0.01)
        assert np.array_equal(back, labels)
        check_positions(out / "seg.dcm", out / "mask.nii.gz")


def _tree(item, name):
    """All content items with this concept name, however deep."""
    for child in item.get("ContentSequence", []):
        if child.get("ConceptNameCodeSequence") and child.ConceptNameCodeSequence[0].CodeMeaning == name:
            yield child
        yield from _tree(child, name)


def test_report_holds_the_volumes_on_the_screen(series, tmp_path):
    source, mask, _ = series
    case = corrected(make_case(review=REVIEW))
    seg = dicom_seg.write(source, mask, case, tmp_path / "seg.dcm")
    dicom_sr.write(source, tmp_path / "seg.dcm", case, tmp_path / "sr.dcm")
    report = pydicom.dcmread(tmp_path / "sr.dcm")
    values = [float(v.MeasuredValueSequence[0].NumericValue) for v in _tree(report, "Volume")]
    # Necrosis 10 x 4 x 4, oedema 20³ - core, enhancing = core - necrosis; then whole tumour and core (cm³).
    assert values == [0.16, 6.8, 1.04, 8.0, 1.2]
    assert {v.MeasuredValueSequence[0].MeasurementUnitsCodeSequence[0].CodeValue for v in _tree(report, "Volume")} == {"cm3"}
    assert [r.ReferencedSOPSequence[0].ReferencedSegmentNumber for r in _tree(report, "Referenced Segment")] == [1, 2, 3]
    assert {r.ReferencedSOPSequence[0].ReferencedSOPInstanceUID for r in _tree(report, "Referenced Segment")} \
        == {seg["sop_instance_uid"]}
    assert (report.CompletionFlag, report.VerificationFlag, report.PreliminaryFlag) == ("PARTIAL", "UNVERIFIED", "PRELIMINARY")
    texts = {p.TextValue for p in _tree(report, "Algorithm Parameters")}
    assert any(text.startswith("reader_review: OUTDATED") for text in texts)


def test_report_refuses_a_segmentation_of_an_older_mask(series, tmp_path):
    source, mask, _ = series
    dicom_seg.write(source, mask, make_case(), tmp_path / "seg.dcm")
    with pytest.raises(InteropError):
        dicom_sr.write(source, tmp_path / "seg.dcm", corrected(make_case()), tmp_path / "sr.dcm")
    assert not (tmp_path / "sr.dcm").exists()


@pytest.mark.parametrize("charset", ["ISO 2022 IR 148", ["", "ISO 2022 IR 148"], ["ISO 2022 IR 6", "ISO 2022 IR 148"]])
def test_turkish_name_survives_the_ways_scanners_declare_it(tmp_path, charset):
    """highdicom refuses these declarations, which are common in real files, although the text is perfectly clear."""
    where = make_series(tmp_path / "source", ORIENTATIONS["axial"], charset=charset)
    mask = save_mask(tmp_path / "source", make_labels(), where, tmp_path / "mask.nii.gz")
    case = make_case()
    dicom_seg.write(tmp_path / "source", mask, case, tmp_path / "seg.dcm")
    dicom_sr.write(tmp_path / "source", tmp_path / "seg.dcm", case, tmp_path / "sr.dcm")
    for name in ("seg.dcm", "sr.dcm"):
        assert str(pydicom.dcmread(tmp_path / name).PatientName) == NAME


def test_headers_that_are_incomplete_or_unclear(tmp_path):
    where = make_series(tmp_path / "source", ORIENTATIONS["axial"])
    mask = save_mask(tmp_path / "source", make_labels(), where, tmp_path / "mask.nii.gz")

    def change(edit):
        for path in (tmp_path / "source").iterdir():
            ds = pydicom.dcmread(path)
            edit(ds)
            ds.save_as(path)

    change(lambda ds: ds.pop("SliceThickness"))
    dicom_seg.write(tmp_path / "source", mask, make_case(), tmp_path / "seg.dcm")
    assert np.array_equal(read_labels(tmp_path / "seg.dcm", where), make_labels())
    # An unknown character set: a guess could file the patient under a garbled name.
    change(lambda ds: setattr(ds, "SpecificCharacterSet", "ISO_IR 999"))
    with pytest.raises(InteropError, match="karakter kümesi") as error:
        dicom_seg.write(tmp_path / "source", mask, make_case(), tmp_path / "second.dcm")
    assert "YILMAZ" not in str(error.value) and not (tmp_path / "second.dcm").exists()
