"""Reading DICOM: small synthetic series with known geometry and known voxel values."""

import struct
import zipfile
import zlib

import numpy as np
import pydicom
import pytest
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.sequence import Sequence
from pydicom.uid import (DeflatedExplicitVRLittleEndian, ExplicitVRLittleEndian, ImplicitVRLittleEndian, JPEG2000Lossless,
                         generate_uid)

from src.prep import dicom as D
from src.prep.dicom import load_volume, scan_folder, unpack_zip
from src.prep.errors import PrepError

MR = "1.2.840.10008.5.1.4.1.1.4"
AXIAL = (1, 0, 0, 0, 1, 0)


def write_slice(path, pixels, position, orientation=AXIAL, spacing=(1.5, 2.0), series="1.2.3", syntax=ExplicitVRLittleEndian,
                **fields):
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID = MR, generate_uid()
    meta.TransferSyntaxUID = syntax
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID, ds.SOPInstanceUID = MR, meta.MediaStorageSOPInstanceUID
    ds.Modality, ds.SeriesInstanceUID, ds.StudyDate = "MR", series, "20240102"
    ds.PatientID, ds.PatientName, ds.PatientBirthDate = "P1", "GIZLI^HASTA", "19700101"
    ds.InstitutionName = "GIZLI HASTANE"
    ds.SeriesDescription = "AX T1"
    ds.ImageOrientationPatient, ds.ImagePositionPatient = list(orientation), [float(p) for p in position]
    ds.PixelSpacing, ds.SliceThickness = list(spacing), 5.0
    pixels = np.asarray(pixels, dtype=np.uint16)
    ds.Rows, ds.Columns = pixels.shape
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    ds.BitsAllocated = ds.BitsStored = 16
    ds.HighBit, ds.PixelRepresentation = 15, 0
    for name, value in fields.items():
        setattr(ds, name, value)
    ds.PixelData = pixels.tobytes()
    ds.save_as(path, enforce_file_format=True)
    return path


def ramp(k, rows=30, columns=20):
    """Voxel value tells its own (column, row, slice) index."""
    r, c = np.mgrid[:rows, :columns]
    return c + 100 * r + 10000 * (k % 6)


def write_series(folder, count=20, step=4.0, skip=(), shuffle=True, start=1000, **fields):
    folder.mkdir(parents=True, exist_ok=True)
    order = [k for k in range(count) if k not in skip]
    if shuffle:
        order = list(np.random.default_rng(0).permutation(order))
    for n, k in enumerate(order):
        write_slice(folder / f"IM{start + n}", ramp(int(k)), (-20, -30, 10 + step * int(k)), InstanceNumber=n + 1, **fields)


def test_volume_is_sorted_by_position_and_placed_correctly(tmp_path):
    write_series(tmp_path / "a")
    (s,) = scan_folder(tmp_path)
    assert s.usable and s.num_slices == 20 and s.slice_spacing == pytest.approx(4.0) and s.plane == "axial"
    volume, affine = load_volume(s)
    assert volume.shape == (20, 30, 20)
    assert volume[3, 7, 5] == 3 + 700 + 50000
    # DICOM: x = -20 + 3 * 2.0 (between columns), y = -30 + 7 * 1.5, z = 10 + 5 * 4; NIfTI flips x and y.
    np.testing.assert_allclose(affine @ [3, 7, 5, 1], [14, 19.5, 30, 1], atol=1e-5)


def test_spacing_comes_from_positions_not_from_the_header_field(tmp_path):
    write_series(tmp_path / "a", SpacingBetweenSlices=1.0)
    assert scan_folder(tmp_path)[0].slice_spacing == pytest.approx(4.0)


def test_oblique_sagittal_series(tmp_path):
    angle = np.deg2rad(20)
    row = np.array([0, np.cos(angle), np.sin(angle)])
    column = np.array([0, np.sin(angle), -np.cos(angle)])
    normal = np.cross(row, column)
    folder = tmp_path / "a"
    folder.mkdir()
    for k in range(20):
        write_slice(folder / f"{k}", ramp(k), 3.0 * k * normal, orientation=(*row, *column), spacing=(1, 1))
    (s,) = scan_folder(tmp_path)
    assert s.plane == "sagittal"
    volume, affine = load_volume(s)
    expected = 4 * row + 9 * column + 3.0 * 6 * normal
    np.testing.assert_allclose((affine @ [4, 9, 6, 1])[:3], expected * [-1, -1, 1], atol=1e-4)
    assert volume[4, 9, 6] == 4 + 900


def test_missing_slice_is_reported_and_interpolated(tmp_path):
    write_series(tmp_path / "a", skip=(9,))
    (s,) = scan_folder(tmp_path)
    assert s.usable and s.missing_slices == 1
    assert [w["code"] for w in s.warnings] == ["missing_slices"]
    volume, affine = load_volume(s)
    assert volume.shape[2] == 20 and affine[2, 2] == pytest.approx(4.0)
    assert volume[2, 3, 9] == pytest.approx((volume[2, 3, 8] + volume[2, 3, 10]) / 2)
    assert volume[2, 3, 10] == 302 + 40000          # the slices after the gap did not move


def test_too_many_missing_slices_make_the_series_unusable(tmp_path):
    write_series(tmp_path / "a", skip=(5, 6, 7, 8))
    (s,) = scan_folder(tmp_path)
    assert not s.usable and "4 kesit eksik" in s.problem
    with pytest.raises(PrepError):
        load_volume(s)


def test_same_image_twice_is_used_once(tmp_path):
    write_series(tmp_path / "a")
    (tmp_path / "copy").mkdir()
    for f in (tmp_path / "a").iterdir():
        (tmp_path / "copy" / f.name).write_bytes(f.read_bytes())
    (s,) = scan_folder(tmp_path)
    assert s.num_slices == 20 and s.warnings[0]["code"] == "duplicate_files"


def test_slices_that_share_one_id_are_all_kept(tmp_path):
    write_series(tmp_path / "a", SOPInstanceUID="1.2.3.4")
    (s,) = scan_folder(tmp_path)
    assert s.num_slices == 20 and not s.warnings


def test_two_echoes_in_one_series_become_two_volumes(tmp_path):
    write_series(tmp_path / "a", EchoTime=20.0)
    write_series(tmp_path / "b", EchoTime=90.0)
    found = scan_folder(tmp_path)
    assert sorted(s.te for s in found) == [20.0, 90.0] and all(s.usable and s.num_slices == 20 for s in found)


def test_two_images_with_slices_between_each_other_are_not_one_volume(tmp_path):
    """Shifted by half a slice distance, a T1 and a T2 echo look like one evenly spaced volume of twice the slices."""
    write_series(tmp_path / "a", EchoTime=20.0)
    write_series(tmp_path / "b", EchoTime=90.0)
    for file in (tmp_path / "b").iterdir():
        ds = pydicom.dcmread(file)
        ds.ImagePositionPatient = [*ds.ImagePositionPatient[:2], ds.ImagePositionPatient[2] + 2.0]
        ds.save_as(file)
    found = scan_folder(tmp_path)
    assert sorted((s.te, s.num_slices, s.slice_spacing) for s in found) == [(20.0, 20, 4.0), (90.0, 20, 4.0)]
    volume, _ = load_volume(found[0])
    assert volume[3, 7, 5] == 3 + 700 + 50000


@pytest.mark.parametrize("half", [lambda k: k % 2 == 0, lambda k: k < 15])
def test_halves_of_repeated_volumes_are_never_offered_as_volumes(tmp_path, half):
    """Two runs, each written in two parts with their own acquisition number: every part alone is half a head."""
    for number in range(4):
        skip = [k for k in range(30) if half(k) != (number % 2 == 0)]
        write_series(tmp_path / str(number), count=30, skip=skip, AcquisitionNumber=number + 1)
    found = scan_folder(tmp_path)
    assert found and not any(s.usable for s in found) and "15 tanesi boş" in found[0].problem


@pytest.mark.parametrize("lost, usable", [(1, True), (8, False)])
def test_a_repeat_that_was_broken_off_is_reported(tmp_path, lost, usable):
    write_series(tmp_path / "a", EchoTime=20.0)
    write_series(tmp_path / "b", skip=range(20 - lost, 20), EchoTime=90.0)
    whole, broken = sorted(scan_folder(tmp_path), key=lambda s: s.te)
    assert whole.usable and [w["code"] for w in whole.warnings] == ["several_volumes"]
    assert broken.usable is usable
    if usable:
        assert "partial_volume" in {w["code"] for w in broken.warnings}


def test_every_other_slice_missing_shows_in_the_image_numbers(tmp_path):
    """Positions alone look like a complete series with thicker steps."""
    write_series(tmp_path / "a", count=40)
    for file in (tmp_path / "a").iterdir():
        ds = pydicom.dcmread(file)
        k = round((ds.ImagePositionPatient[2] - 10) / 4)
        ds.InstanceNumber = k + 1
        file.unlink() if k % 2 else ds.save_as(file)
    (s,) = scan_folder(tmp_path)
    assert s.usable and s.slice_spacing == pytest.approx(8.0) and [w["code"] for w in s.warnings] == ["number_gaps"]


def test_time_series_and_unexplained_repeats_are_refused(tmp_path):
    for t in range(8):
        write_series(tmp_path / "perf" / str(t), count=12, step=6, AcquisitionNumber=t + 1, series="1.2.4")
    for t in range(2):
        write_series(tmp_path / "mystery" / str(t), series="1.2.5")
    found = scan_folder(tmp_path)
    assert len(found) == 2 and not any(s.usable for s in found)
    assert "art arda" in found[0].problem + found[1].problem


def test_localizer_colour_and_other_modalities(tmp_path):
    folder = tmp_path / "loc"
    folder.mkdir()
    for n, o in enumerate([AXIAL, (0, 1, 0, 0, 0, -1), (1, 0, 0, 0, 0, -1)]):
        for k in range(3):
            position = np.cross(o[:3], o[3:]) * 10 * k
            write_slice(folder / f"{n}{k}", ramp(k), position, orientation=o, series="1.2.6")
    (tmp_path / "ct").mkdir()
    write_slice(tmp_path / "ct" / "x", ramp(0), (0, 0, 0), series="1.2.7", Modality="CT",
                SOPClassUID="1.2.840.10008.5.1.4.1.1.2")
    (tmp_path / "rgb").mkdir()
    write_slice(tmp_path / "rgb" / "x", ramp(0), (0, 0, 0), series="1.2.8", SamplesPerPixel=3,
                PhotometricInterpretation="RGB")
    found = scan_folder(tmp_path)
    assert len(found) == 4 and not any(s.usable for s in found)
    assert sum("Renkli" in s.problem for s in found) == 1


def test_different_scale_factor_per_slice_is_applied(tmp_path):
    folder = tmp_path / "a"
    folder.mkdir()
    for k in range(20):
        write_slice(folder / f"{k}", np.full((30, 20), 100), (0, 0, 4 * k), RescaleSlope=1.0 + k, RescaleIntercept=-5)
    volume, _ = load_volume(scan_folder(tmp_path)[0])
    np.testing.assert_allclose(volume[0, 0], 100 * (1.0 + np.arange(20)) - 5)


def test_a_negative_is_turned_with_one_constant_for_all_slices(tmp_path):
    """MONOCHROME1: turning every slice with its own brightest pixel would shift the slices against each other."""
    truth = np.random.default_rng(0).integers(0, 50, (20, 30, 20)) + 40 * np.arange(20)[:, None, None]
    for photometric in ("MONOCHROME1", "MONOCHROME2"):
        folder = tmp_path / photometric
        folder.mkdir()
        for k in range(20):
            write_slice(folder / f"{k}", 4095 - truth[k] if photometric == "MONOCHROME1" else truth[k], (0, 0, 4 * k),
                        PhotometricInterpretation=photometric)
    turned, straight = (load_volume(scan_folder(tmp_path / p)[0])[0] for p in ("MONOCHROME1", "MONOCHROME2"))
    np.testing.assert_allclose(turned, straight)


def test_shear_between_slices_is_undone(tmp_path):
    """Slices shifted sideways by half a pixel each: a straight rod must come out straight."""
    folder = tmp_path / "a"
    folder.mkdir()
    for k in range(20):
        shift = 1.0 * k                              # mm along x; pixels are 1 mm
        pixels = np.zeros((30, 60))
        pixels[:, 40 - k] = 1000                     # always at x = 40 mm
        write_slice(folder / f"{k}", pixels, (shift, 0, 4 * k), spacing=(1, 1))
    volume, affine = load_volume(scan_folder(tmp_path)[0])
    assert np.abs(affine[:3, :3].T @ affine[:3, :3] - np.diag([1, 1, 16])).max() < 1e-6
    columns = volume[:, 15, :].argmax(axis=0)
    assert len(set(columns)) == 1
    assert (affine @ [columns[0], 0, 0, 1])[0] == pytest.approx(-40)
    assert volume.max() == pytest.approx(1000)


def test_uneven_distances_are_resampled(tmp_path):
    folder = tmp_path / "a"
    folder.mkdir()
    places = 4.0 * np.arange(20) + np.where(np.arange(20) % 2, 0.6, 0.0)
    for k, z in enumerate(places):
        write_slice(folder / f"{k}", np.full((30, 20), 100 + 10 * z), (0, 0, z))
    (s,) = scan_folder(tmp_path)
    assert [w["code"] for w in s.warnings] == ["uneven_slices"]
    volume, affine = load_volume(s)
    z = affine[2, 3] + affine[2, 2] * np.arange(volume.shape[2])
    inside = z <= places[-1]
    np.testing.assert_allclose(volume[0, 0][inside], 100 + 10 * z[inside], atol=1.0)


def multi_frame(path, frames=20):
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID = "1.2.840.10008.5.1.4.1.1.4.1", generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID, ds.SOPInstanceUID = meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID
    ds.Modality, ds.SeriesInstanceUID, ds.SeriesDescription, ds.PatientID = "MR", "1.9", "T2 FLAIR", "P1"

    def one(**fields):
        item = Dataset()
        for name, value in fields.items():
            setattr(item, name, value)
        return Sequence([item])

    shared = Dataset()
    shared.PixelMeasuresSequence = one(PixelSpacing=[1.0, 1.0], SliceThickness=3.0)
    shared.PlaneOrientationSequence = one(ImageOrientationPatient=list(AXIAL))
    shared.MREchoSequence = one(EffectiveEchoTime=120.0)
    shared.MRTimingAndRelatedParametersSequence = one(RepetitionTime=9000.0, FlipAngle=90.0)
    shared.MRModifierSequence = one(InversionTimes=2500.0)
    ds.SharedFunctionalGroupsSequence = Sequence([shared])
    per_frame, pixels = [], []
    for k in range(frames)[::-1]:                    # stored head first
        item = Dataset()
        item.PlanePositionSequence = one(ImagePositionPatient=[0.0, 0.0, 3.0 * k])
        item.PixelValueTransformationSequence = one(RescaleSlope=2.0, RescaleIntercept=1.0)
        per_frame.append(item)
        pixels.append(np.full((30, 20), k, dtype=np.uint16))
    ds.PerFrameFunctionalGroupsSequence = Sequence(per_frame)
    ds.NumberOfFrames, ds.Rows, ds.Columns = frames, 30, 20
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    ds.BitsAllocated = ds.BitsStored = 16
    ds.HighBit, ds.PixelRepresentation = 15, 0
    ds.PixelData = np.stack(pixels).tobytes()
    ds.save_as(path, enforce_file_format=True)


def test_multi_frame_file(tmp_path):
    multi_frame(tmp_path / "enhanced.dcm")
    (s,) = scan_folder(tmp_path)
    assert (s.usable, s.num_slices, s.tr, s.te, s.ti) == (True, 20, 9000.0, 120.0, 2500.0)
    assert len(s.files) == 1
    volume, affine = load_volume(s)
    np.testing.assert_allclose(volume[0, 0], 2 * np.arange(20) + 1)
    assert affine[2, 2] == pytest.approx(3.0)


def test_compressed_pixels(tmp_path):
    """Lossless JPEG 2000 written by SimpleITK's own encoder must give the same numbers."""
    import SimpleITK as sitk

    folder = tmp_path / "a"
    folder.mkdir()
    writer = sitk.ImageFileWriter()
    writer.KeepOriginalImageUIDOn()
    writer.SetUseCompression(True)
    writer.SetCompressor("JPEG2000")
    for k in range(20):
        image = sitk.GetImageFromArray((ramp(k, 64, 64)[None]).astype(np.uint16))
        for tag, value in {"0008|0060": "MR", "0008|0016": MR, "0008|0018": generate_uid(), "0020|000e": "1.2.3",
                           "0020|0032": f"0\\0\\{4 * k}", "0020|0037": "1\\0\\0\\0\\1\\0", "0010|0020": "P1",
                           "0028|0030": "1\\1"}.items():
            image.SetMetaData(tag, value)
        writer.SetFileName(str(folder / f"{k:02d}.dcm"))
        writer.Execute(image)
    assert pydicom.dcmread(folder / "00.dcm").file_meta.TransferSyntaxUID == JPEG2000Lossless
    # SimpleITK opens the file by its name: that must also work in "Masaüstü" on Windows.
    folder = folder.rename(tmp_path / "Masaüstü ığş")
    volume, _ = load_volume(scan_folder(folder)[0])
    assert volume[3, 7, 5] == 3 + 700 + 50000


# ---- hostile or broken files ------------------------------------------------------------------
def test_junk_files_are_skipped(tmp_path):
    write_series(tmp_path / "a")
    good = next((tmp_path / "a").iterdir()).read_bytes()
    (tmp_path / "text.txt").write_text("hello" * 100)
    (tmp_path / "empty").write_bytes(b"")
    (tmp_path / "half.dcm").write_bytes(good[:300])
    (tmp_path / "noise.dcm").write_bytes(b"\0" * 128 + b"DICM" + np.random.default_rng(1).bytes(5000))
    (tmp_path / "DICOMDIR").write_bytes(good)
    (tmp_path / "link").symlink_to("/etc")
    found = [s for s in scan_folder(tmp_path) if s.usable]
    assert len(found) == 1 and found[0].num_slices == 20


def test_damaged_header_costs_only_its_own_file(tmp_path):
    """A wrong length inside a number field makes pydicom raise BytesLengthException, which is no ValueError."""
    write_series(tmp_path / "a")
    victim = tmp_path / "a" / "damaged"
    write_slice(victim, ramp(0), (-20, -30, 200), InstanceNumber=99)
    raw = victim.read_bytes()
    for tag in (b"\x28\x00\x10\x00US", b"\x28\x00\x02\x00US"):        # Rows, SamplesPerPixel: 2 bytes -> 1
        at = raw.index(tag) + 6
        victim.write_bytes(raw[:at] + b"\x01\x00" + raw[at + 2:at + 3] + raw[at + 4:])
        (s,) = [s for s in scan_folder(tmp_path) if s.usable]
        assert s.num_slices == 20


def test_truncated_pixels_give_a_clear_error(tmp_path):
    write_series(tmp_path / "a")
    victim = sorted((tmp_path / "a").iterdir())[3]
    victim.write_bytes(victim.read_bytes()[:-500])
    with pytest.raises(PrepError) as error:
        load_volume(scan_folder(tmp_path)[0])
    assert error.value.code == "pixels"


def test_deflated_bomb_is_never_unpacked(tmp_path, monkeypatch):
    path = write_slice(tmp_path / "x", ramp(0), (0, 0, 0), syntax=DeflatedExplicitVRLittleEndian)
    monkeypatch.setattr(zlib, "decompressobj", lambda *a, **k: pytest.fail("unpacked"))
    monkeypatch.setattr(zlib, "decompress", lambda *a, **k: pytest.fail("unpacked"))
    with pytest.raises(PrepError):
        scan_folder(tmp_path)
    assert path.exists()


def test_absurd_header_values(tmp_path):
    write_series(tmp_path / "ok")
    folder = tmp_path / "bad"
    folder.mkdir()
    for k in range(12):
        write_slice(folder / f"{k}", ramp(k), (0, 0, 5 * k), series="1.66", Rows=65535, Columns=65535)
        write_slice(folder / f"z{k}", ramp(k), (0, 0, 5 * k), series="1.67", spacing=(0, 0))
        write_slice(folder / f"d{k}", ramp(k), (0, 0, 5 * k), series="1.68", orientation=(1, 0, 0, 1, 0, 0))
    found = scan_folder(tmp_path)
    assert [s.usable for s in found].count(True) == 1 and len(found) == 4


def test_folder_without_dicom(tmp_path):
    with pytest.raises(PrepError) as error:
        scan_folder(tmp_path)
    assert error.value.code == "no_dicom"
    with pytest.raises(PrepError):
        scan_folder(tmp_path / "missing")


def test_no_identity_leaves_the_reader(tmp_path):
    write_series(tmp_path / "a")
    write_series(tmp_path / "b", series="1.2.9", PatientID="P2")
    found = scan_folder(tmp_path)
    text = repr(found) + repr([vars(s) for s in found])
    for secret in ("GIZLI", "19700101", "P1", "P2", "HASTANE"):
        assert secret not in text
    assert [s.subject for s in found] == [0, 1] and found[0].study_date == "20240102"


def test_file_without_preamble(tmp_path):
    folder = tmp_path / "a"
    write_series(folder, syntax=ImplicitVRLittleEndian)
    for f in folder.iterdir():
        ds = pydicom.dcmread(f)
        body = tmp_path / "body"
        ds.save_as(body, enforce_file_format=False)
        raw = body.read_bytes()
        length = struct.unpack("<I", raw[140:144])[0]
        f.write_bytes(raw[144 + length:])            # drop preamble, magic word and file meta
        body.unlink()
    (s,) = scan_folder(folder)
    assert load_volume(s)[0][3, 7, 5] == 3 + 700 + 50000


# ---- ZIP -----------------------------------------------------------------------------------------------
def test_zip_names_are_never_used(tmp_path):
    source = tmp_path / "s.zip"
    slice_file = write_slice(tmp_path / "x", ramp(0), (0, 0, 0)).read_bytes()
    with zipfile.ZipFile(source, "w") as z:
        z.writestr("../../evil.dcm", slice_file)
        z.writestr("C:\\Windows\\CON", slice_file)
        z.writestr("/etc/AHMET_YILMAZ.dcm", slice_file)
        z.writestr("scan.nii.gz", b"123")
        z.writestr("__MACOSX/._x", b"1")
    target = tmp_path / "out"
    assert unpack_zip(source, target) == 4
    assert sorted(p.name for p in target.iterdir()) == ["000001.dcm", "000002.dcm", "000003.dcm", "000004.nii.gz"]
    assert not (tmp_path.parent / "evil.dcm").exists()


def test_zip_bomb_is_stopped_and_cleaned_up(tmp_path, monkeypatch):
    source = tmp_path / "b.zip"
    with zipfile.ZipFile(source, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("a.dcm", b"x" * 100)
        z.writestr("zeros.dcm", b"\0" * (80 * 1024 * 1024))
    with pytest.raises(PrepError) as error:
        unpack_zip(source, tmp_path / "out")
    assert error.value.code == "zip_bomb" and not (tmp_path / "out").exists()
    monkeypatch.setattr(D, "MAX_ZIP_BYTES", 1024 * 1024)
    with pytest.raises(PrepError) as error:
        unpack_zip(source, tmp_path / "out")
    assert error.value.code == "zip_too_large"
    monkeypatch.setattr(D, "MAX_ZIP_ENTRIES", 1)
    with pytest.raises(PrepError) as error:
        unpack_zip(source, tmp_path / "out")
    assert error.value.code == "zip_too_many"


@pytest.mark.parametrize("content", [b"not a zip", b"PK\x03\x04" + b"\0" * 50, b""])
def test_broken_zip(tmp_path, content):
    (tmp_path / "x.zip").write_bytes(content)
    with pytest.raises(PrepError):
        unpack_zip(tmp_path / "x.zip", tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_zip_does_not_touch_a_folder_in_use(tmp_path):
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "keep").write_text("x")
    with zipfile.ZipFile(tmp_path / "x.zip", "w") as z:
        z.writestr("a", b"1")
    with pytest.raises(PrepError):
        unpack_zip(tmp_path / "x.zip", tmp_path / "out")
    assert (tmp_path / "out" / "keep").read_text() == "x"


def test_zip_with_wrong_checksum(tmp_path):
    with zipfile.ZipFile(tmp_path / "x.zip", "w") as z:
        z.writestr("a", b"hello world")
    raw = (tmp_path / "x.zip").read_bytes().replace(b"hello world", b"hellO world")
    (tmp_path / "x.zip").write_bytes(raw)
    with pytest.raises(PrepError):
        unpack_zip(tmp_path / "x.zip", tmp_path / "out")
