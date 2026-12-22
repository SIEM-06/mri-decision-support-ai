"""Tests for the upload checks that need no server."""

import numpy as np
import pytest

nib = pytest.importorskip("nibabel")

from backend.quality import input_problem, quality_warnings, sequence_facts  # noqa: E402
from src.brats.data import MODALITIES  # noqa: E402

LPS = np.diag([-1.0, -1.0, 1.0, 1.0])


def _arrays(dtype=np.float32, shape=(12, 10, 8)):
    rng = np.random.default_rng(0)
    return {m: (rng.random(shape) * 1000).astype(dtype) for m in MODALITIES}


def test_good_input_has_no_problem():
    assert input_problem(_arrays()) is None
    assert input_problem(_arrays(np.int16)) is None


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_one_non_finite_voxel_is_a_problem(bad):
    arrays = _arrays()
    arrays["t1ce"][11, 9, 7] = bad
    message = input_problem(arrays)
    assert "T1ce" in message and "geçersiz" in message and "FLAIR" not in message


def test_a_value_too_large_for_the_model_counts_as_non_finite():
    arrays = _arrays(np.float64)
    arrays["t2"][0, 0, 0] = 1e300           # becomes infinite in float32, which the model uses
    assert "T2" in input_problem(arrays)


def test_the_same_scan_uploaded_twice_is_a_problem():
    arrays = _arrays()
    arrays["t2"] = arrays["t1"].astype(np.float64)       # same values in another number format
    message = input_problem(arrays)
    assert "T1 ve T2" in message and "aynı" in message
    arrays["t2"][5, 5, 5] += 1
    assert input_problem(arrays) is None


def test_checks_do_not_copy_the_whole_volume():
    import tracemalloc

    arrays = _arrays(np.int16, (64, 128, 128))
    arrays["t2"] = arrays["t1"].copy()
    image = nib.Nifti1Image(arrays["flair"], LPS)
    tracemalloc.start()
    assert input_problem(arrays) is not None
    sequence_facts(image, arrays["flair"])
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < arrays["flair"].nbytes / 2


def test_near_constant_is_judged_as_before():
    data = np.full((8, 8, 8), 500, dtype=np.int16)
    image = nib.Nifti1Image(data, LPS)
    assert sequence_facts(image, data)["near_constant"] is True
    data[0, 0, 0] = 501
    assert sequence_facts(image, data)["near_constant"] is True
    data[:4] = 400
    facts = sequence_facts(image, data)
    assert facts["near_constant"] is False and facts["all_zero"] is False


def _facts(affine, shape):
    data = np.random.default_rng(1).integers(1, 1000, size=shape).astype(np.int16)
    return sequence_facts(nib.Nifti1Image(data, affine), data)


def test_other_axis_orders_are_not_a_warning_because_the_model_input_is_reoriented():
    # The same 240 x 240 x 155 grid, stored slices-first.
    slices_first = np.array([[0, 1.0, 0, 0], [0, 0, 1.0, 0], [1.0, 0, 0, 0], [0, 0, 0, 1]])
    facts = {m: _facts(slices_first, (155, 240, 240)) for m in MODALITIES}
    assert quality_warnings(facts) == []


def test_sequences_on_one_grid_but_stored_differently_are_aligned():
    shape = (12, 10, 8)
    mirrored = np.diag([1.0, -1.0, 1.0, 1.0])
    mirrored[0, 3] = -(shape[0] - 1)         # the same positions, counted from the other end
    facts = {m: _facts(LPS, shape) for m in MODALITIES} | {"t2": _facts(mirrored, shape)}
    assert [w["code"] for w in quality_warnings(facts)] == ["shape"]
