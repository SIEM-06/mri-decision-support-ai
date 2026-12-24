"""Tests for BraTS case discovery, patient-level splitting and label conversion."""

import shutil

import numpy as np
import pytest

nib = pytest.importorskip("nibabel")

from src.brats.data import (  # noqa: E402
    MODALITIES,
    brats_labels_to_regions,
    enforce_nesting,
    find_cases,
    load_split,
    regions_to_brats_labels,
    save_split,
    split_cases,
)


def test_find_cases_returns_four_modalities_and_label_per_case(fake_brats_dir):
    cases = find_cases(fake_brats_dir)
    assert len(cases) == 8
    first = cases[0]
    assert first["case_id"] == "BraTS20_Training_001"
    assert len(first["image"]) == len(MODALITIES) == 4
    # Order must always be flair, t1, t1ce, t2: the model's channels depend on it.
    for path, modality in zip(first["image"], MODALITIES):
        assert path.endswith(f"_{modality}.nii.gz")
    assert first["label"].endswith("_seg.nii.gz")


def test_find_cases_skips_case_with_missing_modality(fake_brats_dir, tmp_path):
    root = tmp_path / "data"
    shutil.copytree(fake_brats_dir, root)
    (root / "BraTS20_Training_003" / "BraTS20_Training_003_t2.nii.gz").unlink()
    ids = [c["case_id"] for c in find_cases(root)]
    assert "BraTS20_Training_003" not in ids
    assert len(ids) == 7


def test_find_cases_accepts_misnamed_segmentation_file(fake_brats_dir, tmp_path):
    # BraTS2020 case 355 ships its mask as "W39_1998.09.19_Segm.nii".
    root = tmp_path / "data"
    shutil.copytree(fake_brats_dir, root)
    case_dir = root / "BraTS20_Training_002"
    (case_dir / "BraTS20_Training_002_seg.nii.gz").rename(case_dir / "W39_1998.09.19_Segm.nii.gz")
    case = next(c for c in find_cases(root) if c["case_id"] == "BraTS20_Training_002")
    assert case["label"].endswith("W39_1998.09.19_Segm.nii.gz")


def test_find_cases_raises_when_folder_has_no_cases(tmp_path):
    with pytest.raises(FileNotFoundError):
        find_cases(tmp_path)


def test_split_is_disjoint_and_covers_every_patient():
    ids = [f"case_{i:03d}" for i in range(100)]
    split = split_cases(ids, val_fraction=0.15, test_fraction=0.15, seed=42)
    train, val, test = set(split["train"]), set(split["val"]), set(split["test"])
    assert len(val) == 15 and len(test) == 15 and len(train) == 70
    assert not (train & val) and not (train & test) and not (val & test)
    assert train | val | test == set(ids)


def test_split_is_reproducible_regardless_of_input_order():
    ids = [f"case_{i:03d}" for i in range(50)]
    a = split_cases(ids, seed=7)
    b = split_cases(list(reversed(ids)), seed=7)
    assert a == b
    assert split_cases(ids, seed=8)["test"] != a["test"]


def test_split_keeps_at_least_one_patient_in_each_part_for_tiny_datasets():
    split = split_cases(["a", "b", "c", "d"])
    assert all(len(split[k]) >= 1 for k in ("train", "val", "test"))


def test_split_round_trips_through_json(tmp_path):
    split = split_cases([f"c{i}" for i in range(20)], seed=1)
    path = tmp_path / "split.json"
    save_split(split, path)
    assert load_split(path) == split


def test_labels_to_regions_follows_brats_definitions():
    # 0 background, 1 necrotic core, 2 edema, 4 enhancing tumour
    label = np.array([0, 1, 2, 4])
    regions = brats_labels_to_regions(label)
    assert regions.shape == (3, 4)
    assert regions[0].tolist() == [0, 1, 0, 1]  # TC = 1 + 4
    assert regions[1].tolist() == [0, 1, 1, 1]  # WT = 1 + 2 + 4
    assert regions[2].tolist() == [0, 0, 0, 1]  # ET = 4


def test_regions_to_labels_inverts_labels_to_regions():
    label = np.random.default_rng(0).choice([0, 1, 2, 4], size=(6, 6, 6))
    assert np.array_equal(regions_to_brats_labels(brats_labels_to_regions(label)), label)


def test_enforce_nesting_drops_core_outside_whole_tumour_and_enhancing_outside_core():
    # voxel:            0  1  2  3
    tc = np.array([1, 1, 0, 0])
    wt = np.array([1, 0, 1, 0])  # voxel 1: model says "core" but not "tumour"
    et = np.array([1, 1, 1, 0])  # voxels 1, 2: "enhancing" outside the core
    nested = enforce_nesting(np.stack([tc, wt, et]))
    assert nested[0].tolist() == [1, 0, 0, 0]
    assert nested[1].tolist() == [1, 0, 1, 0]
    assert nested[2].tolist() == [1, 0, 0, 0]
    # After nesting, labels -> regions gives back exactly the same masks.
    assert np.array_equal(brats_labels_to_regions(regions_to_brats_labels(nested)), nested)


def test_a_patient_in_two_groups_or_two_folders_is_refused(fake_brats_dir, tmp_path):
    (tmp_path / "split.json").write_text('{"train": ["a", "b"], "val": ["c"], "test": ["b"]}')
    with pytest.raises(ValueError, match="must not overlap"):
        load_split(tmp_path / "split.json")
    shutil.copytree(fake_brats_dir / "BraTS20_Training_001", tmp_path / "copy1/BraTS20_Training_001")
    shutil.copytree(fake_brats_dir / "BraTS20_Training_001", tmp_path / "copy2/BraTS20_Training_001")
    with pytest.raises(ValueError, match="more than once"):
        find_cases(tmp_path)
