"""Tests for removing small blobs from predicted masks."""

import numpy as np
import pytest

pytest.importorskip("scipy")

from src.brats.data import enforce_nesting  # noqa: E402
from src.brats.postprocess import postprocess_regions, remove_small_components  # noqa: E402


def _cube(mask, corner, size):
    i, j, k = corner
    mask[i:i + size, j:j + size, k:k + size] = True


def test_small_blob_is_removed_and_big_blob_is_kept_unchanged():
    mask = np.zeros((20, 20, 20), dtype=bool)
    _cube(mask, (2, 2, 2), 4)      # 64 voxels: the "tumour"
    _cube(mask, (15, 15, 15), 2)   # 8 voxels: noise
    cleaned = remove_small_components(mask, min_voxels=10)
    assert cleaned.sum() == 64
    assert cleaned[2:6, 2:6, 2:6].all()
    assert not cleaned[15:17, 15:17, 15:17].any()


def test_blob_of_exactly_the_limit_is_kept():
    mask = np.zeros((10, 10, 10), dtype=bool)
    _cube(mask, (1, 1, 1), 2)      # 8 voxels
    assert remove_small_components(mask, min_voxels=8).sum() == 8
    assert remove_small_components(mask, min_voxels=9).sum() == 0


def test_voxels_touching_only_at_a_corner_count_as_one_blob():
    mask = np.zeros((5, 5, 5), dtype=bool)
    mask[1, 1, 1] = mask[2, 2, 2] = True   # diagonal neighbours: 26-connectivity joins them
    assert remove_small_components(mask, min_voxels=2).sum() == 2


def test_zero_limit_or_empty_mask_changes_nothing():
    mask = np.zeros((6, 6, 6), dtype=bool)
    mask[0, 0, 0] = True
    assert np.array_equal(remove_small_components(mask, 0), mask)
    empty = np.zeros((6, 6, 6), dtype=bool)
    assert not remove_small_components(empty, 5).any()


def test_rejects_non_3d_input():
    with pytest.raises(ValueError, match="3D"):
        remove_small_components(np.zeros((3, 4, 4, 4), dtype=bool), 2)


def test_postprocess_off_by_default_only_nests():
    rng = np.random.default_rng(0)
    regions = rng.random((3, 8, 8, 8)) > 0.6
    assert np.array_equal(postprocess_regions(regions), enforce_nesting(regions))


def test_postprocess_removes_small_blobs_in_every_region_and_keeps_nesting():
    regions = np.zeros((3, 24, 24, 24), dtype=bool)
    # A real nested tumour: WT 8^3, TC 4^3 inside it, ET 2^3 inside the core.
    _cube(regions[1], (4, 4, 4), 8)
    _cube(regions[0], (6, 6, 6), 4)
    _cube(regions[2], (7, 7, 7), 2)
    # Noise: a small WT blob far away with "core" and "enhancing" on top of it.
    _cube(regions[1], (18, 18, 18), 3)   # 27 voxels
    _cube(regions[0], (18, 18, 18), 2)
    regions[2, 18, 18, 18] = True

    out = postprocess_regions(regions, min_component_voxels=30)
    tc, wt, et = out.astype(bool)
    assert not wt[17:, 17:, 17:].any() and not tc[17:, 17:, 17:].any() and not et[17:, 17:, 17:].any()
    assert wt.sum() == 8 ** 3                      # the big tumour survives intact
    assert tc.sum() == 4 ** 3 and et.sum() == 0    # ET (8 voxels) is below the limit -> removed
    assert not (tc & ~wt).any() and not (et & ~tc).any()   # still nested
    assert out.dtype == np.uint8
