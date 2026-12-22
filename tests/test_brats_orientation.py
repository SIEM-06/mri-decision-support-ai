"""The same scan stored with another axis order must give the same answer, on its own grid."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("monai")
nib = pytest.importorskip("nibabel")
from monai.transforms import (  # noqa: E402
    Compose, EnsureChannelFirstd, EnsureTyped, LoadImaged, NormalizeIntensityd,
)
from nibabel.orientations import axcodes2ornt, io_orientation, ornt_transform  # noqa: E402

from src.brats.data import MODALITIES, find_cases  # noqa: E402
from src.brats.orientation import from_lps, to_lps  # noqa: E402
from src.brats.predict import InputError, predict_case  # noqa: E402
from src.brats.stability import stability_map  # noqa: E402
from src.brats.transforms import eval_transforms  # noqa: E402

LAYOUTS = ["RAS", "SAR", "PIL"]      # flipped, and with the axes in another order


def _reoriented(image, codes):
    """The same patient, stored with other axes (nibabel keeps the affine consistent)."""
    return image.as_reoriented(ornt_transform(io_orientation(image.affine), axcodes2ornt(codes)))


@pytest.fixture(scope="module")
def lps_paths(tmp_path_factory):
    """Four LPS sequences on a grid with three different side lengths, so mixed-up axes cannot hide."""
    folder = tmp_path_factory.mktemp("lps")
    rng = np.random.default_rng(3)
    affine = np.diag([-1.0, -1.0, 2.0, 1.0])
    affine[:3, 3] = [5.0, 30.0, -7.0]
    out = []
    for modality in MODALITIES:
        data = rng.normal(500, 60, size=(40, 36, 32)).astype(np.float32)
        data[:4] = 0                  # background
        nib.save(nib.Nifti1Image(data, affine), folder / f"{modality}.nii.gz")
        out.append(folder / f"{modality}.nii.gz")
    return out


def _copy(paths, folder, codes):
    folder.mkdir(exist_ok=True)
    out = []
    for path, code in zip(paths, codes):
        nib.save(_reoriented(nib.load(path), code), folder / path.name)
        out.append(folder / path.name)
    return out


@pytest.mark.parametrize("codes", ["LPS", *LAYOUTS])
def test_to_lps_and_back_is_exact(codes):
    original = _reoriented(nib.Nifti1Image(np.arange(24, dtype=np.int16).reshape(2, 3, 4),
                                           np.diag([-1.0, -2.0, 3.0, 1.0])), codes)
    data = np.asarray(original.dataobj)
    lps, affine = to_lps(data, original.affine)
    assert nib.aff2axcodes(affine) == ("L", "P", "S")
    assert np.array_equal(lps, np.arange(24).reshape(2, 3, 4))
    assert np.array_equal(from_lps(lps, original.affine), data)


@pytest.mark.parametrize("codes", LAYOUTS)
def test_prediction_does_not_depend_on_the_stored_orientation(tiny_checkpoint, lps_paths, tmp_path, codes):
    reference = predict_case(tiny_checkpoint, lps_paths, tmp_path / "lps_seg.nii.gz")
    copies = _copy(lps_paths, tmp_path / codes, [codes] * 4)
    result = predict_case(tiny_checkpoint, copies, tmp_path / "copy_seg.nii.gz")

    mask, scan = nib.load(tmp_path / "copy_seg.nii.gz"), nib.load(copies[0])
    assert mask.shape == scan.shape and np.allclose(mask.affine, scan.affine)     # on the input's own grid
    expected = nib.load(tmp_path / "lps_seg.nii.gz")
    assert len(np.unique(np.asarray(expected.dataobj))) > 1                         # a mask worth comparing
    assert np.array_equal(np.asarray(_reoriented(mask, "LPS").dataobj), np.asarray(expected.dataobj))
    assert result["volumes_cm3"] == reference["volumes_cm3"]


def test_sequences_stored_with_different_axes_are_brought_together(tiny_checkpoint, lps_paths, tmp_path):
    predict_case(tiny_checkpoint, lps_paths, tmp_path / "a.nii.gz")
    mixed = _copy(lps_paths, tmp_path / "mixed", ["LPS", "RAS", "LPS", "RAS"])
    predict_case(tiny_checkpoint, mixed, tmp_path / "b.nii.gz")
    assert np.array_equal(nib.load(tmp_path / "a.nii.gz").get_fdata(), nib.load(tmp_path / "b.nii.gz").get_fdata())


def test_lps_input_reaches_the_model_bit_for_bit_as_before(fake_brats_dir):
    """The published test scores were measured with this older loading code; they stay valid only if it matches."""
    case = find_cases(fake_brats_dir)[0]
    before = Compose([
        LoadImaged(keys=["image"]), EnsureChannelFirstd(keys=["image"]),
        NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
        EnsureTyped(keys=["image"], track_meta=False),
    ])({"image": case["image"]})["image"]
    now = eval_transforms(with_label=False)({"image": case["image"]})["image"]
    assert now.dtype == before.dtype and torch.equal(torch.as_tensor(now), torch.as_tensor(before))


# ---- unusable input must fail loudly, never look like "no tumour" -------------
@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_one_broken_voxel_is_an_error_not_an_empty_mask(tiny_checkpoint, lps_paths, tmp_path, bad):
    paths = _copy(lps_paths, tmp_path / "bad", ["LPS"] * 4)
    image = nib.load(paths[2])
    data = np.asarray(image.dataobj).copy()
    data[20, 20, 16] = bad
    nib.save(nib.Nifti1Image(data, image.affine), paths[2])
    with pytest.raises(InputError, match="T1ce.*geçersiz"):
        predict_case(tiny_checkpoint, paths, tmp_path / "seg.nii.gz")
    assert not (tmp_path / "seg.nii.gz").exists()


def test_different_grid_sizes_are_refused_clearly(tiny_checkpoint, lps_paths, tmp_path):
    paths = _copy(lps_paths, tmp_path / "small", ["LPS"] * 4)
    image = nib.load(paths[1])
    nib.save(nib.Nifti1Image(np.asarray(image.dataobj)[:-1], image.affine), paths[1])
    with pytest.raises(InputError, match="boyut"):
        predict_case(tiny_checkpoint, paths, tmp_path / "seg.nii.gz")


def test_a_file_without_a_usable_orientation_is_refused(tiny_checkpoint, lps_paths, tmp_path):
    paths = _copy(lps_paths, tmp_path / "flat", ["LPS"] * 4)
    image = nib.load(paths[0])
    broken = nib.Nifti1Image(np.asarray(image.dataobj), None)
    broken.header["sform_code"] = 1
    broken.header["srow_x"] = [1, 0, 0, 0]
    broken.header["srow_y"] = [0, 1, 0, 0]
    broken.header["srow_z"] = [0, 0, 0, 0]
    with open(tmp_path / "flair.nii", "wb") as fh:
        broken.header.write_to(fh)
        fh.write(b"\0" * 4 + np.asarray(image.dataobj).tobytes(order="F"))
    with pytest.raises(InputError, match="affine"):
        predict_case(tiny_checkpoint, [tmp_path / "flair.nii", *paths[1:]], tmp_path / "seg.nii.gz")


def test_progress_is_reported_in_order(tiny_checkpoint, lps_paths, tmp_path):
    stages = []
    predict_case(tiny_checkpoint, lps_paths, tmp_path / "seg.nii.gz", progress=stages.append)
    assert stages == ["prepare", "model"]


# ---- stability map ---------------------------------------------------------------
def test_stability_map_describes_the_four_mirrored_views(tiny_checkpoint, lps_paths, tmp_path):
    result = stability_map(tiny_checkpoint, lps_paths, tmp_path / "stability.nii.gz")
    image, scan = nib.load(tmp_path / "stability.nii.gz"), nib.load(lps_paths[0])
    values = np.asarray(image.dataobj)
    assert values.dtype == np.uint8 and set(np.unique(values)) <= {0, 1, 2}
    assert values.shape == scan.shape and np.allclose(image.affine, scan.affine)
    assert result["status"] == "done" and result["error"] is None and result["views"] == 4
    assert result["disagree_cm3"] == pytest.approx((values > 0).sum() * 2 / 1000)      # voxels are 2 mm³
    plain = predict_case(tiny_checkpoint, lps_paths, tmp_path / "seg.nii.gz")["volumes_cm3"]
    for region, span in result["volumes_cm3"].items():
        assert span["min"] <= plain[region] <= span["max"]          # the normal result is one of the views


def test_disagreement_counts_the_minority_of_votes():
    from src.brats.stability import disagreement

    # five voxels, whole-tumour votes 0..4 out of 4; the other regions are empty
    views = [np.stack([np.zeros(5), np.arange(5) > v, np.zeros(5)]).astype(bool) for v in range(4)]
    assert disagreement(views).tolist() == [0, 1, 2, 1, 0]
