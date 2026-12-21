"""Tests for the 3D SegResNet wrapper and checkpoint files."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("monai")

from src.brats.model import (  # noqa: E402
    build_model,
    load_checkpoint,
    predict_probabilities,
    predict_regions,
    save_checkpoint,
)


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


# ---- whole-volume prediction and test-time augmentation ----------------

class _PointwiseModel(torch.nn.Module):
    """Looks at each voxel alone, so mirroring the input just mirrors the output."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.conv = torch.nn.Conv3d(4, 3, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class _RampModel(torch.nn.Module):
    """Ignores the image and outputs a ramp along the first spatial axis."""

    def forward(self, x):
        b, _, h, w, d = x.shape
        ramp = torch.linspace(-3, 3, h).view(1, 1, h, 1, 1)
        return ramp.expand(b, 3, h, w, d).clone()


def test_probabilities_are_between_zero_and_one_and_match_predict_regions():
    model = build_model(init_filters=8)
    image = torch.randn(4, 24, 24, 24)
    probs = predict_probabilities(model, image, (16, 16, 16), "cpu")
    assert probs.shape == (3, 24, 24, 24) and probs.dtype == torch.float32
    assert 0.0 <= probs.min() and probs.max() <= 1.0
    assert torch.equal(predict_regions(model, image, (16, 16, 16), "cpu"), probs > 0.5)


def test_tta_gives_the_same_answer_for_a_model_that_mirrors_perfectly():
    model = _PointwiseModel()
    image = torch.randn(4, 12, 10, 8)
    plain = predict_probabilities(model, image, (12, 10, 8), "cpu")
    tta = predict_probabilities(model, image, (12, 10, 8), "cpu", tta=True)
    assert torch.allclose(plain, tta, atol=1e-6)


def test_tta_mirrors_each_prediction_back_before_averaging():
    # For the ramp model only the flip along the first axis changes anything:
    # that view, mirrored back, is the reversed ramp. Average = (3 * ramp + reversed) / 4.
    image = torch.zeros(4, 9, 5, 5)
    tta = predict_probabilities(_RampModel(), image, (9, 5, 5), "cpu", tta=True)
    ramp = torch.sigmoid(torch.linspace(-3, 3, 9))
    expected = (3 * ramp + ramp.flip(0)) / 4
    assert torch.allclose(tta[0, :, 2, 2], expected, atol=1e-6)
    assert torch.allclose(tta[2, :, 0, 4], expected, atol=1e-6)


def test_mirrored_views_average_to_the_tta_answer():
    from src.brats.model import mirrored_views

    model = build_model(init_filters=8)
    image = torch.randn(4, 24, 24, 24)
    views = list(mirrored_views(model, image, (16, 16, 16), "cpu"))
    assert len(views) == 4
    assert torch.equal(views[0], predict_probabilities(model, image, (16, 16, 16), "cpu"))
    tta = predict_probabilities(model, image, (16, 16, 16), "cpu", tta=True)
    assert torch.allclose(sum(views) / 4, tta, atol=1e-6)


def test_non_finite_model_output_is_an_error():
    class Broken(torch.nn.Module):
        def forward(self, x):
            return torch.full((x.shape[0], 3, *x.shape[2:]), float("nan"))

    with pytest.raises(FloatingPointError):
        predict_probabilities(Broken(), torch.zeros(4, 8, 8, 8), (8, 8, 8), "cpu")
