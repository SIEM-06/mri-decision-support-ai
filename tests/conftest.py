"""Shared fixtures: a tiny fake BraTS dataset so tests run in seconds on CPU."""

import locale

import pytest


@pytest.fixture(autouse=True)
def same_locale():
    """SimpleITK's DICOM *writer* (used by tests only) sets the locale of the whole process to "C".

    After that Python decodes the output of other programs as ASCII, so a later test that starts a script and reads a
    Turkish message failed, or not, depending on which tests happened to run before it in the same worker.
    """
    before = locale.setlocale(locale.LC_ALL)
    yield
    if locale.setlocale(locale.LC_ALL) != before:
        locale.setlocale(locale.LC_ALL, before)


@pytest.fixture(scope="session")
def fake_brats_dir(tmp_path_factory):
    pytest.importorskip("nibabel")
    from src.brats.synthetic import make_synthetic_dataset

    root = tmp_path_factory.mktemp("fake_brats")
    make_synthetic_dataset(root, num_cases=8, shape=(32, 32, 32), seed=0)
    return root


@pytest.fixture(scope="session")
def tiny_checkpoint(fake_brats_dir, tmp_path_factory):
    """A real (but barely trained) checkpoint, enough to run the full pipeline."""
    pytest.importorskip("monai")
    from src.brats.train import train

    out = tmp_path_factory.mktemp("tiny_model")
    train(fake_brats_dir, out, epochs=1, roi_size=(32, 32, 32), init_filters=8, batch_size=2, num_workers=0)
    return out / "best_model.pt"
