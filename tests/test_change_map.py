"""The change map on an artificial head whose movement and tumour change are known exactly."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import SimpleITK as sitk
from nibabel.affines import apply_affine
from scipy import ndimage

from src.change.change import (EDGE_MM, ChangeError, Study, _carry, _new_foci, change_map, edge_shell_cm3)
from src.change.register import Volume, edge_agreement, register, resample

MM = 2.0
SHAPE = (72, 80, 64)
LPS = np.diag([-MM, -MM, MM, 1.0])
LPS[:3, 3] = [71.0, 79.0, -63.0]                 # the middle of the grid is at 0, 0, 0 mm


def _points(shape=SHAPE, affine=LPS) -> np.ndarray:
    """(3, i, j, k) scanner mm of every voxel."""
    index = np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing="ij"), axis=-1)
    return np.moveaxis(apply_affine(affine, index), -1, 0)


def _ball(centre, radius, points) -> np.ndarray:
    return ((points - np.reshape(centre, (3, 1, 1, 1))) ** 2).sum(axis=0) <= radius**2


def _turn(degrees: float, shift) -> np.ndarray:
    a = np.deg2rad(degrees)
    matrix = np.array([[np.cos(a), -np.sin(a), 0, 0], [np.sin(a), np.cos(a), 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
    matrix[:3, 3] = shift
    return matrix


@dataclass
class Head:
    """A brain with random folds, seen in a scanner position (``pose``: brain mm -> scanner mm) on a grid."""

    seed: int = 0
    pose: np.ndarray = None
    affine: np.ndarray = None
    shape: tuple = SHAPE
    tumour: tuple = ((20.0, 5.0, 0.0), 14.0)      # centre (brain mm), radius
    core: float = 8.0
    extra: tuple = ()                             # further balls (centre, radius)
    brightness: float = 1.0

    def write(self, folder: Path) -> Study:
        folder.mkdir(parents=True, exist_ok=True)
        affine = LPS if self.affine is None else self.affine
        to_brain = np.eye(4) if self.pose is None else np.linalg.inv(self.pose)
        points = _points(self.shape, affine)
        points = np.moveaxis(apply_affine(to_brain, np.moveaxis(points, 0, -1)), -1, 0)

        rng = np.random.default_rng(self.seed)
        folds = sum(ndimage.gaussian_filter(rng.normal(size=SHAPE), s) * s**1.5 for s in (1.5, 3.0))
        folds = (folds - folds.min()) / np.ptp(folds) * 100.0 + 50.0
        index = np.moveaxis(apply_affine(np.linalg.inv(LPS), np.moveaxis(points, 0, -1)), -1, 0)
        image = ndimage.map_coordinates(folds, index, order=1, mode="nearest")
        brain = ((points / np.reshape([56.0, 66.0, 50.0], (3, 1, 1, 1))) ** 2).sum(axis=0) <= 1

        labels = np.zeros(self.shape, dtype=np.uint8)
        for centre, radius in (self.tumour, *self.extra):
            if radius:
                labels[_ball(centre, radius, points) & brain] = 2
        if self.tumour[1]:
            labels[_ball(self.tumour[0], self.core, points) & brain] = 1
            labels[_ball(self.tumour[0], self.core / 2, points) & brain] = 4
        image[labels > 0] += 60.0
        noise = np.random.default_rng(self.seed + 1000).normal(0, 2, self.shape)
        image = np.where(brain, np.clip(image + noise, 1, None) ** self.brightness, 0).astype(np.float32)
        nib.save(nib.Nifti1Image(image, affine), folder / "scan.nii.gz")
        nib.save(nib.Nifti1Image(labels, affine), folder / "mask.nii.gz")
        return Study(folder / "scan.nii.gz", folder / "mask.nii.gz")


def _sphere_cm3(radius: float) -> float:
    return 4 / 3 * np.pi * radius**3 / 1000


def _codes(result: dict) -> set[str]:
    return {w["code"] for w in result["warnings"]}


POSE = _turn(12.0, [6.0, -9.0, 5.0])


@pytest.fixture(scope="module")
def grown(tmp_path_factory):
    """Radius 14 -> 20 mm, plus a new 12 mm ball far away; the head turned by 12 degrees, other brightness."""
    folder = tmp_path_factory.mktemp("grown")
    earlier = Head(pose=POSE, brightness=1.2).write(folder / "a")
    later = Head(tumour=((20.0, 5.0, 0.0), 20.0), extra=(((-28.0, -10.0, 8.0), 6.0),)).write(folder / "b")
    return change_map(earlier, later, folder / "out"), folder


# ---- the whole way ------------------------------------------------------------------------
def test_the_known_movement_is_recovered(grown):
    registration = grown[0]["registration"]
    assert registration["ok"] is True and registration["quality"] > 0.7
    assert registration["rotation_deg"] == pytest.approx(12.0, abs=0.5)
    assert registration["shift_mm"] == pytest.approx(np.linalg.norm([6, 9, 5]), abs=0.7)


def test_known_growth_is_measured_and_put_in_the_right_place(grown):
    result, folder = grown
    whole = result["regions"]["WT"]
    new_ball = _sphere_cm3(6)
    assert whole["earlier_cm3"] == pytest.approx(_sphere_cm3(14), rel=0.05)
    assert whole["later_cm3"] == pytest.approx(_sphere_cm3(20) + new_ball, rel=0.05)
    assert whole["grown_cm3"] == pytest.approx(_sphere_cm3(20) - _sphere_cm3(14) + new_ball, rel=0.05)
    assert whole["shrunk_cm3"] < 0.1
    assert whole["percent"] == pytest.approx((whole["later_cm3"] / whole["earlier_cm3"] - 1) * 100)

    image = nib.load(folder / "out" / "change.nii.gz")
    data = np.asarray(image.dataobj)
    assert image.get_data_dtype() == np.uint8 and np.allclose(image.affine, LPS) and data.shape == SHAPE
    points = _points()
    assert data[_ball((20, 5, 0), 11, points)].min() == data[_ball((20, 5, 0), 11, points)].max() == 1       # stayed
    shell = _ball((20, 5, 0), 19, points) & ~_ball((20, 5, 0), 16, points)
    assert (data[shell] == 2).mean() > 0.99                                                                   # new
    assert data[~_ball((20, 5, 0), 22, points) & ~_ball((-28, -10, 8), 8, points)].max() == 0


def test_the_files_agree_with_the_numbers(grown):
    result, folder = grown
    voxel = MM**3 / 1000
    for name, file in (("WT", "change.nii.gz"), ("ET", "change_et.nii.gz")):
        data = np.asarray(nib.load(folder / "out" / file).dataobj)
        region = result["regions"][name]
        for value, key in ((1, "stable_cm3"), (2, "grown_cm3"), (3, "shrunk_cm3")):
            assert (data == value).sum() * voxel == pytest.approx(region[key])
    assert set(result["files"]) == {p.name for p in (folder / "out").iterdir()}
    json.dumps(result)                                          # nothing but plain numbers and text


def test_a_separate_new_focus_is_listed_with_a_point_inside_it(grown):
    foci = grown[0]["new_foci"]
    assert len(foci) == 1                                       # the grown rim of the old tumour is not a focus
    voxels = _ball((-28, -10, 8), 6, _points()).sum()
    assert foci[0]["volume_cm3"] == pytest.approx(voxels * MM**3 / 1000)
    assert np.linalg.norm(np.subtract(foci[0]["key_mm"], [-28, -10, 8])) < 4


def test_an_unchanged_tumour_is_reported_as_below_the_uncertainty(tmp_path):
    result = change_map(Head(pose=POSE).write(tmp_path / "a"), Head().write(tmp_path / "b"), tmp_path / "out")
    assert result["new_foci"] == []
    for name in ("WT", "TC", "ET"):
        region = result["regions"][name]
        assert region["below_uncertainty"] is True
        assert max(region["grown_cm3"], region["shrunk_cm3"]) < 0.5 * result["boundary_uncertainty_cm3"][name]
    # The volumes cannot be confused by carrying the mask over: the balance closes.
    whole = result["regions"]["WT"]
    assert whole["earlier_cm3"] + whole["grown_cm3"] - whole["shrunk_cm3"] == pytest.approx(whole["later_cm3"], abs=0.02)
    message = next(w["message"] for w in result["warnings"] if w["code"] == "below_uncertainty")
    assert "tüm tümör" in message and "anlamına da gelmez" in message


def test_the_storage_order_and_voxel_size_of_the_files_do_not_matter(tmp_path):
    """Earlier: stored right-left mirrored with slices first and 3 mm thick. Later: slices from the head down."""
    affine = np.zeros((4, 4))
    affine[2, 0], affine[0, 1], affine[1, 2], affine[3, 3] = 3.0, 2.0, 2.0, 1.0      # axes S, R, A
    affine[:3, 3] = [-73.0, -81.0, -67.0]
    earlier = Head(pose=POSE, affine=affine, shape=(46, 74, 82)).write(tmp_path / "a")
    down = np.diag([-MM, MM, -MM, 1.0])
    down[:3, 3] = [71.0, -79.0, 63.0]
    later = Head(tumour=((20.0, 5.0, 0.0), 19.0), affine=down).write(tmp_path / "b")
    result = change_map(earlier, later, tmp_path / "out")
    assert result["registration"]["rotation_deg"] == pytest.approx(12.0, abs=1.0)
    assert result["regions"]["WT"]["grown_cm3"] == pytest.approx(_sphere_cm3(19) - _sphere_cm3(14), rel=0.08)
    saved = nib.load(tmp_path / "out" / "change.nii.gz")
    assert np.allclose(saved.affine, down)
    assert np.asarray(saved.dataobj)[_ball((20, 5, 0), 11, _points(SHAPE, down))].min() == 1
    assert "thick_slices" in _codes(result)


def test_a_vanished_and_a_first_tumour(tmp_path):
    none = Head(tumour=((0.0, 0.0, 0.0), 0.0))
    with_tumour = Head(pose=POSE)
    gone = change_map(with_tumour.write(tmp_path / "a"), none.write(tmp_path / "b"), tmp_path / "gone")["regions"]["WT"]
    assert gone["later_cm3"] == 0 and gone["percent"] == -100 and gone["below_uncertainty"] is False
    assert gone["shrunk_cm3"] == pytest.approx(gone["earlier_cm3"], abs=0.02)
    first = change_map(Study(tmp_path / "b/scan.nii.gz", tmp_path / "b/mask.nii.gz"),
                       Study(tmp_path / "a/scan.nii.gz", tmp_path / "a/mask.nii.gz"), tmp_path / "first")
    assert first["regions"]["WT"]["percent"] is None            # nothing to take a percentage of
    assert first["regions"]["WT"]["grown_cm3"] == first["regions"]["WT"]["later_cm3"]
    assert len(first["new_foci"]) == 1


# ---- refusing -----------------------------------------------------------------------------------
def test_two_different_heads_give_no_map_and_remove_an_old_one(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "change.nii.gz").write_bytes(b"map of an earlier attempt")
    result = change_map(Head(seed=1).write(tmp_path / "a"), Head(seed=2).write(tmp_path / "b"), out)
    assert result["registration"]["ok"] is False
    assert result["reason"]["code"] == "not_aligned" and "aynı" in result["reason"]["message"]
    assert result["regions"] is None and result["files"] == [] and list(out.iterdir()) == []


def _cut(study: Study, folder: Path, keep: slice) -> Study:
    """The same scan with slices missing (empty, as after skull-stripping a short scan)."""
    folder.mkdir()
    for source in (study.reference_image, study.mask):
        image = nib.load(source)
        data = np.zeros(image.shape, dtype=image.get_data_dtype())
        data[:, :, keep] = np.asarray(image.dataobj)[:, :, keep]
        nib.save(nib.Nifti1Image(data, image.affine), folder / Path(source).name)
    return Study(folder / "scan.nii.gz", folder / "mask.nii.gz")


def test_a_tumour_outside_the_other_scan_is_not_called_growth(tmp_path):
    full = Head(tumour=((10.0, 5.0, 26.0), 14.0)).write(tmp_path / "full")
    # The tumour spans z = 12..40 mm. Cut at about 37 mm: a small part is missing. Cut at about 11 mm: all of it.
    partly = change_map(_cut(full, tmp_path / "p", slice(0, 48)), full, tmp_path / "out1")
    assert partly["reason"] is None and partly["outside_cm3"]["earlier"] == 0
    all_gone = change_map(_cut(full, tmp_path / "q", slice(0, 34)), full, tmp_path / "out2")
    assert all_gone["registration"]["ok"] is False and all_gone["reason"]["code"] == "not_covered"
    assert not (tmp_path / "out2" / "change.nii.gz").exists()

    some = change_map(_cut(full, tmp_path / "r", slice(0, 47)), full, tmp_path / "out3")       # cut at 30 mm
    assert some["reason"] is None and "outside_view" in _codes(some)
    # The cap of the ball more than 5 mm beyond the cut (from 34 mm up to 40 mm) is left out of the comparison.
    cap = _ball((10, 5, 26), 14, _points()) & (_points()[2] > 34)
    assert some["outside_cm3"] == {"earlier": 0.0, "later": pytest.approx(cap.sum() * MM**3 / 1000, rel=0.25)}
    whole = some["regions"]["WT"]
    assert whole["grown_cm3"] == pytest.approx(
        whole["later_cm3"] - whole["earlier_cm3"] - some["outside_cm3"]["later"], abs=0.1)


@pytest.mark.parametrize("damage, words", [
    ("mask_grid", "aynı ızgarada değil"), ("labels", "bilinmeyen etiketler"), ("nan", "geçersiz değerler"),
    ("empty", "boş"), ("not_nifti", "okunamadı"), ("no_brain", "beyin bulunamadı"),
])
def test_unusable_files_are_explained(tmp_path, damage, words):
    good = Head().write(tmp_path / "a")
    image, labels = (np.asarray(nib.load(p).dataobj).copy() for p in (good.reference_image, good.mask))
    affine = LPS.copy()
    if damage == "mask_grid":
        affine[0, 3] += 5
    elif damage == "labels":
        labels[0, 0, 0] = 9
    elif damage == "nan":
        image[5, 5, 5] = np.nan
    elif damage == "empty":
        image[:] = 7
    elif damage == "no_brain":
        image[:] = 0
        image[30:34, 30:34, 30:34] = 5
    nib.save(nib.Nifti1Image(image, LPS), tmp_path / "scan.nii.gz")
    nib.save(nib.Nifti1Image(labels, affine), tmp_path / "mask.nii.gz")
    if damage == "not_nifti":
        (tmp_path / "scan.nii.gz").write_bytes(b"not an image")
    with pytest.raises(ChangeError, match=words):
        change_map(Study(tmp_path / "scan.nii.gz", tmp_path / "mask.nii.gz"), good, tmp_path / "out")


# ---- the parts -------------------------------------------------------------------------------------
def _volume(study: Study) -> Volume:
    image = np.asarray(nib.load(study.reference_image).dataobj)
    return Volume(image, image > 0, np.asarray(nib.load(study.mask).dataobj) > 0, nib.load(study.reference_image).affine)


def test_the_registration_is_exactly_repeatable_and_below_one_voxel(tmp_path):
    later, earlier = _volume(Head().write(tmp_path / "b")), _volume(Head(pose=POSE, brightness=0.8).write(tmp_path / "a"))
    threads = sitk.ProcessObject.GetGlobalDefaultNumberOfThreads()
    first, second = register(later, earlier), register(later, earlier)
    assert sitk.ProcessObject.GetGlobalDefaultNumberOfThreads() == threads        # the setting is put back
    assert (first.matrix == second.matrix).all() and first.quality == second.quality
    points = apply_affine(LPS, np.argwhere(later.brain)[::500])
    error = np.linalg.norm(apply_affine(first.matrix, points) - apply_affine(POSE, points), axis=1)
    assert error.max() < MM / 2


def test_quality_falls_when_the_scans_are_moved_apart(tmp_path):
    volume = _volume(Head().write(tmp_path / "a"))
    quality = [edge_agreement(volume, volume, _turn(0, [mm, 0, 0])) for mm in (0, 2, 5)]
    assert quality[0] == pytest.approx(1.0, abs=1e-3) and quality[0] > quality[1] > quality[2]


def test_a_carried_mask_keeps_its_volume_even_when_it_is_thin():
    points = _points()
    threads = np.zeros(SHAPE, dtype=bool)
    threads[24:48:4, 30:50, 24:40:4] = True                             # one voxel thick
    regions = np.stack([threads, _ball((0, 0, 0), 40, points), threads])        # TC, WT, ET
    matrix = _turn(17.0, [3.3, 1.7, -3.0])
    carried = _carry(regions, LPS, matrix, SHAPE, LPS)
    for before, after in zip(regions, carried):
        assert after.sum() == pytest.approx(before.sum(), rel=0.01)
    # Why not simply cut at one half: thin parts vanish.
    assert (resample(threads, LPS, matrix, SHAPE, LPS) >= 0.5).sum() < 0.8 * threads.sum()
    assert not (carried[2] & ~carried[0]).any() and not (carried[0] & ~carried[1]).any()


def test_the_edge_shell_is_surface_times_thickness():
    box = np.zeros((20, 20, 20), dtype=bool)
    box[5:15, 5:15, 5:15] = True
    assert edge_shell_cm3(box, np.ones(3), 1.0) == pytest.approx(6 * 100 / 1000)
    assert edge_shell_cm3(box, np.ones(3), 0.5) == pytest.approx(3 * 100 / 1000)
    whole = np.ones((10, 10, 10), dtype=bool)                          # a mask that reaches the border has a surface too
    assert edge_shell_cm3(whole, np.ones(3), 1.0) == pytest.approx(0.6)
    # 3 mm slices: top and bottom (100 mm² each) count 3 mm; the four sides are 10 x 30 mm.
    assert edge_shell_cm3(whole, np.array([1.0, 1.0, 3.0]), 1.0) == pytest.approx((4 * 300 + 2 * 100 * 3) / 1000)
    assert set(EDGE_MM) == {"WT", "TC", "ET"}


def test_what_counts_as_a_new_focus():
    affine = np.eye(4)
    earlier = np.zeros((60, 60, 60), dtype=bool)
    earlier[10:20, 10:20, 10:20] = True
    later = earlier.copy()
    later[21:27, 10:20, 10:20] = True               # one voxel away from the old edge: could be a shifted edge
    later[40:46, 40:46, 40:46] = True               # 0.216 cm³, far away
    later[50:54, 10:14, 10:14] = True               # 0.064 cm³: a speck
    later[5:12, 40:50, 40:50] = True                # far away, but the earlier scan did not show this place
    unseen = np.zeros_like(later)
    unseen[5:8, 40:50, 40:50] = True
    foci = _new_foci(later, earlier, unseen, affine)
    assert [round(f["volume_cm3"], 3) for f in foci] == [0.216]
    assert all(40 <= v < 46 for v in foci[0]["key_mm"])
    assert _new_foci(np.roll(earlier, 2, axis=0), earlier, np.zeros_like(earlier), affine) == []


def test_a_scan_with_the_skull_on_still_works_but_says_so(tmp_path):
    def add_skull(study: Study) -> Study:
        image = nib.load(study.reference_image)
        data = np.asarray(image.dataobj).copy()
        brain = data > 0
        skull = ndimage.binary_dilation(brain, iterations=4) & ~ndimage.binary_dilation(brain, iterations=1)
        data[skull] = 220
        data += np.random.default_rng(5).uniform(0.5, 4, data.shape).astype(np.float32)
        nib.save(nib.Nifti1Image(data, image.affine), study.reference_image)
        return study

    earlier, later = Head(pose=POSE).write(tmp_path / "a"), Head().write(tmp_path / "b")
    brain = tmp_path / "brain.nii.gz"
    nib.save(nib.Nifti1Image((np.asarray(nib.load(later.reference_image).dataobj) > 0).astype(np.uint8), LPS), brain)
    result = change_map(add_skull(earlier), replace(add_skull(later), brain_mask=brain), tmp_path / "out")
    assert result["registration"]["ok"] is True and "brain_unknown" in _codes(result)
    assert result["registration"]["rotation_deg"] == pytest.approx(12.0, abs=1.0)
