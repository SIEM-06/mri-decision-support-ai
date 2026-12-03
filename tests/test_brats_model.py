"""Tests for the 3D SegResNet wrapper and checkpoint files."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("monai")

from src.brats.model import build_model, load_checkpoint, save_checkpoint  # noqa: E402


def test_model_maps_four_modalities_to_three_region_maps():
    model = build_model(init_filters=8).eval()
    with torch.no_grad():
        out = model(torch.zeros(1, 4, 32, 32, 32))
    assert tuple(out.shape) == (1, 3, 32, 32, 32)


def test_checkpoint_restores_identical_model_and_its_settings(tmp_path):
    torch.manual_seed(0)
    model = build_model(init_filters=8).eval()
    path = tmp_path / "model.pt"
    save_checkpoint(path, model, config={"init_filters": 8, "roi_size": [32, 32, 32]}, epoch=3, best_dice=0.5)

    restored, ckpt = load_checkpoint(path)
    x = torch.randn(1, 4, 32, 32, 32)
    with torch.no_grad():
        assert torch.allclose(model(x), restored(x))
    assert ckpt["config"]["roi_size"] == [32, 32, 32]
    assert ckpt["epoch"] == 3
    assert not restored.training  # loaded models come back ready for inference
