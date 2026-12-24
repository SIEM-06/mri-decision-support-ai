"""The whole preparation on synthetic heads, with a stand-in for the brain finder (tested separately)."""

import json

import nibabel as nib
import numpy as np
import pytest
import SimpleITK as sitk

from src.brats.orientation import to_lps
from src.prep import pipeline as P
from src.prep.dicom import scan_folder
from src.prep.errors import PrepError
from src.prep.pipeline import Prepared, prepare, to_native, to_sitk
from tests.test_prep_dicom import write_slice
from tests.test_prep_register import head

BRAIN_MM = 190.0


def world(contrast, seed=1):
    """A brain inside a bright shell ("skull"), 2 mm voxels; the shell differs between contrasts."""
    data, inside = head(seed, contrast=contrast)
    grid = np.stack(np.meshgrid(*[np.linspace(-1, 1, 96)] * 3, indexing="ij"))
    radius = (grid[0] / 0.65) ** 2 + (grid[1] / 0.8) ** 2 + (grid[2] / 0.6) ** 2
    data = np.where((radius > 1.15) & (radius < 1.4), 1500 if contrast == 1 else 300, np.clip(data, 0, None))
    affine = np.diag([-2.0, -2.0, 2.0, 1.0])                 # LPS, like most scanners
    affine[:3, 3] = [95, 95, -95]
    return data.astype(np.float32), affine, inside


@pytest.fixture
def fake_brain(monkeypatch):
    """The brain finder answers with the true ellipsoid."""
    _, affine, inside = world(1)
    monkeypatch.setattr(P, "find_brain", lambda image: to_sitk(inside.astype(np.float32), affine))


def save(path, data, affine):
    nib.save(nib.Nifti1Image(data, affine), str(path))
    return path


def moved(data, affine, angles, shift, spacing=(2.0, 2.0, 2.0)):
    """The same head scanned after a movement, with other voxels."""
    still = to_sitk(data, affine)
    truth = sitk.Euler3DTransform((0, 0, 0), *np.deg2rad(angles), shift)
    size = [int(192 / s) for s in spacing]
    image = sitk.Resample(still, size, truth.GetInverse(), sitk.sitkLinear, (-95.0, -95.0, -95.0), spacing,
                          (1.0, 0, 0, 0, 1, 0, 0, 0, 1), 0.0)
    return sitk.GetArrayFromImage(image).transpose(2, 1, 0), P._affine_of(image)


@pytest.fixture
def raw_visit(tmp_path):
    t1ce, affine, inside = world(1)
    t2, _, _ = world(2)
    return {"t1ce": save(tmp_path / "a.nii.gz", t1ce, affine),
            "t2": save(tmp_path / "b.nii.gz", *moved(t2, affine, (5, -3, 7), (6, -4, 3), (1.5, 1.5, 3.0)))}, t2, inside


def test_raw_scans_become_aligned_stripped_one_millimetre_images(raw_visit, fake_brain, tmp_path):
    inputs, t2, inside = raw_visit
    seen = []
    result = prepare(inputs, tmp_path / "out", lambda *event: seen.append(event))
    assert set(result.images) == {"t1ce", "t2"} and result.reference_role == "t1ce" and not result.unchanged
    images = {r: nib.load(p) for r, p in result.images.items()}
    mask = np.asarray(nib.load(result.brain_mask).dataobj) > 0
    for image in images.values():
        np.testing.assert_allclose(image.header.get_zooms(), 1.0)
        assert nib.aff2axcodes(image.affine) == ("L", "P", "S")
        assert not np.asarray(image.dataobj)[~mask].any()          # exactly zero, not almost
    assert mask.sum() / 1000 == pytest.approx(inside.sum() * 8 / 1000, rel=0.02)
    # The moved T2 lies back where the unmoved one would have been.
    still = to_sitk(t2, world(1)[1])
    grid = to_sitk(np.zeros(mask.shape, np.uint8), images["t2"].affine)
    expected = sitk.GetArrayFromImage(sitk.Resample(still, grid, sitk.Transform(), sitk.sitkLinear, 0.0)).transpose(2, 1, 0)
    assert np.corrcoef(expected[mask], np.asarray(images["t2"].dataobj)[mask])[0, 1] > 0.9
    align = [s for s in result.steps if s["code"] == "align"][0]
    assert align["ok"] and align["quality"] > 0.4
    assert [e[0] for e in seen] == ["read", "read", "brain", "align", "write", "write"] and seen[-1][1] == seen[-1][2]


def test_mask_returns_to_every_source_grid(raw_visit, fake_brain, tmp_path):
    inputs, _, inside = raw_visit
    result = prepare(inputs, tmp_path / "out")
    mask = nib.load(result.brain_mask)
    lesion = np.zeros(mask.shape, np.uint8)
    lesion[60:90, 70:100, 40:60] = 4
    path = save(tmp_path / "lesion.nii.gz", lesion, mask.affine)
    back = nib.load(to_native(path, result, tmp_path / "back.nii.gz"))
    source = nib.load(inputs["t1ce"])
    assert back.shape == source.shape and np.allclose(back.affine, source.affine)
    assert set(np.unique(back.dataobj)) == {0, 4}
    assert (np.asarray(back.dataobj) > 0).sum() * 8 == pytest.approx(30 * 30 * 20, rel=0.12)
    # Centre of the lesion in millimetres is the same on the reference scan ...
    centre = lambda img: nib.affines.apply_affine(img.affine, np.argwhere(np.asarray(img.dataobj) > 0).mean(axis=0))
    np.testing.assert_allclose(centre(back), centre(nib.load(path)), atol=0.6)
    # ... and moved by the known movement on the T2.
    on_t2 = nib.load(to_native(path, result, tmp_path / "t2.nii.gz", role="t2"))
    truth = sitk.Euler3DTransform((0, 0, 0), *np.deg2rad((5, -3, 7)), (6, -4, 3))
    flip = np.array([-1, -1, 1])
    np.testing.assert_allclose(centre(on_t2) * flip, truth.TransformPoint((centre(back) * flip).tolist()), atol=1.2)


def test_result_survives_saving_and_holds_no_identity(raw_visit, fake_brain, tmp_path):
    result = prepare(raw_visit[0], tmp_path / "out")
    result.save(tmp_path / "out" / "prepared.json")
    assert Prepared.load(tmp_path / "out" / "prepared.json") == Prepared(**json.loads(json.dumps(vars(result))))


def test_scan_of_another_head_is_left_out(raw_visit, fake_brain, tmp_path):
    inputs, _, _ = raw_visit
    other, affine, _ = world(2, seed=5)
    inputs["flair"] = save(tmp_path / "c.nii.gz", other, affine)
    result = prepare(inputs, tmp_path / "out")
    assert "flair" not in result.images and "t2" in result.images
    assert [(w["code"], w["role"]) for w in result.warnings] == [("registration_failed", "flair")]


def test_prepared_input_passes_through_untouched(tmp_path):
    data, inside = head(1, size=96)
    big = np.kron(np.where(inside, data + 100, 0), np.ones((2, 2, 2), np.float32))[20:-20, 20:-20, 20:-20]
    affine = np.diag([-1.0, -1.0, 1.0, 1.0])
    inputs = {r: save(tmp_path / f"{r}.nii.gz", big * k, affine) for k, r in enumerate(("flair", "t1ce", "t2"), 1)}
    before = {r: p.read_bytes() for r, p in inputs.items()}
    result = prepare(inputs, tmp_path / "out")
    assert result.unchanged and result.images == {r: str(p) for r, p in inputs.items()}
    assert {r: p.read_bytes() for r, p in inputs.items()} == before and not list((tmp_path / "out").iterdir())
    mask = save(tmp_path / "m.nii.gz", (big > 0).astype(np.uint8), affine)
    back = nib.load(to_native(mask, result, tmp_path / "n.nii.gz"))
    np.testing.assert_array_equal(np.asarray(back.dataobj), big > 0)


def test_dicom_folder_to_prepared_images(fake_brain, tmp_path):
    """From files on a CD to model input, with the patient's name nowhere in the result."""
    data, affine, _ = world(1)
    for series, volume in (("1.1", data), ("1.2", world(2)[0])):
        folder = tmp_path / "cd" / series
        folder.mkdir(parents=True)
        for k in range(volume.shape[2]):
            write_slice(folder / f"{k}", volume[:, :, k].T, (-95, -95, -95 + 2 * k), spacing=(2, 2), series=series,
                        SeriesDescription="AX T1 POST AYSE" if series == "1.1" else "AX T2")
    from src.prep.series import guess_roles
    found = guess_roles(scan_folder(tmp_path / "cd"))
    result = prepare({r: found[r] for r in ("t1ce", "t2")}, tmp_path / "out")
    result.save(tmp_path / "out" / "prepared.json")
    assert set(result.images) == {"t1ce", "t2"}
    native = nib.load(result.native_reference)
    np.testing.assert_allclose(native.affine, affine, atol=1e-4)
    np.testing.assert_allclose(np.asarray(native.dataobj), np.trunc(data), atol=1e-3)
    import gzip
    for file in (tmp_path / "out").iterdir():
        content = gzip.decompress(file.read_bytes()) if file.name.endswith(".gz") else file.read_bytes()
        for secret in (b"GIZLI", b"AYSE", b"19700101"):
            assert secret not in content


def test_partial_and_thick_scans_raise_warnings(raw_visit, fake_brain, tmp_path):
    inputs, t2, _ = raw_visit
    half, affine = moved(t2, world(1)[1], (0, 0, 0), (0, 0, 0), (2.0, 2.0, 6.0))
    affine[2, 3] += 6.0 * 10
    inputs["t2"] = save(tmp_path / "half.nii.gz", half[:, :, 10:], affine)
    result = prepare(inputs, tmp_path / "out")
    assert {w["code"] for w in result.warnings} == {"thick_slices", "partial_coverage"}


@pytest.mark.parametrize("keep, warned", [(slice(None), False), (slice(38, None), True), (slice(None, 60), True)])
def test_a_reference_that_was_cut_off_is_reported(keep, warned, monkeypatch, tmp_path):
    """The other scans are measured against the brain found in the reference, so only this check can notice."""
    data, affine, inside = world(1)
    cut = affine.copy()
    cut[2, 3] += 2.0 * (keep.start or 0)
    monkeypatch.setattr(P, "find_brain", lambda image: to_sitk(inside[:, :, keep].astype(np.float32), cut))
    result = prepare({"t1ce": save(tmp_path / "cut.nii.gz", data[:, :, keep], cut)}, tmp_path / "out")
    assert [w["code"] for w in result.warnings] == ["partial_coverage"] * warned


def test_grid_follows_a_scan_stored_in_another_order(fake_brain, tmp_path):
    data, affine, _ = world(1)
    turned = nib.Nifti1Image(data, affine).as_reoriented(np.array([[1, 1], [2, -1], [0, 1]]))     # sagittal storage
    result = prepare({"t1ce": save(tmp_path / "s.nii.gz", np.asarray(turned.dataobj), turned.affine)}, tmp_path / "out")
    image = nib.load(result.images["t1ce"])
    lps, _ = to_lps(np.asarray(image.dataobj), image.affine)
    np.testing.assert_array_equal(lps, np.asarray(image.dataobj))


@pytest.mark.parametrize("content", [b"", b"no nifti", b"\x1f\x8b" + b"\0" * 30])
def test_broken_nifti(content, tmp_path):
    (tmp_path / "x.nii.gz").write_bytes(content)
    with pytest.raises(PrepError):
        prepare({"t1": tmp_path / "x.nii.gz"}, tmp_path / "out")


def test_bad_requests(tmp_path):
    data, affine, _ = world(1)
    for inputs, code in (({}, "no_input"), ({"pet": "x"}, "unknown_role")):
        with pytest.raises(PrepError) as error:
            prepare(inputs, tmp_path / "out")
        assert error.value.code == code
    data[0, 0, 0] = np.nan
    with pytest.raises(PrepError) as error:
        prepare({"t1": save(tmp_path / "nan.nii.gz", data, affine)}, tmp_path / "out")
    assert error.value.code == "not_finite"
