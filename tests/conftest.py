"""Shared fixtures: a tiny fake BraTS dataset so tests run in seconds on CPU."""

import pytest


@pytest.fixture(scope="session")
def fake_brats_dir(tmp_path_factory):
    pytest.importorskip("nibabel")
    from src.brats.synthetic import make_synthetic_dataset

    root = tmp_path_factory.mktemp("fake_brats")
    make_synthetic_dataset(root, num_cases=8, shape=(32, 32, 32), seed=0)
    return root
