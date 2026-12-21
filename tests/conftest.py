"""Shared fixtures: a tiny fake BraTS dataset so tests run in seconds on CPU."""

import pytest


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


# ---- Pieces another branch (wt/core) delivers ------------------------------------
# The server calls them directly; until that branch is merged the tests use these stand-ins.
# Each one is only installed when the real thing is missing, so after the merge they do nothing
# and this block can be deleted.
def _install_stand_ins():
    try:
        import functools
        import inspect

        import numpy as np

        import backend.cases as cases
        import backend.quality as quality
    except ImportError:         # e.g. monai is not installed: those tests are skipped anyway
        return

    if not hasattr(quality, "input_problem"):
        def input_problem(arrays):
            for name, data in arrays.items():
                if not np.isfinite(data).all():
                    return f"{name}: sonlu olmayan (NaN) değer var."
            names = list(arrays)
            for i, a in enumerate(names):
                for b in names[i + 1:]:
                    if arrays[a].any() and np.array_equal(arrays[a], arrays[b]):
                        return f"{a} ve {b} aynı görüntü."
            return None
        quality.input_problem = input_problem

    if "progress" not in inspect.signature(cases.predict_case).parameters:
        real = cases.predict_case

        @functools.wraps(real)
        def predict_case(*args, progress=None, **kwargs):
            for stage in ("prepare", "model"):
                if progress:
                    progress(stage)
            return real(*args, **kwargs)
        cases.predict_case = predict_case


_install_stand_ins()
