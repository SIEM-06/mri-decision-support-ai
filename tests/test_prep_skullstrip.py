"""The brain finder: the weights are the published ones and the arithmetic matches the published description."""

import numpy as np
import pytest
import SimpleITK as sitk
from scipy import ndimage

from src.prep import skullstrip as K
from src.prep.errors import PrepError


def test_weights_are_the_published_numbers():
    kernels, decision, _ = K._network()
    assert len(kernels) == 25 and sum(k.numel() for k in kernels) + 32 == 146_237 and decision.shape == (15,)


def test_damaged_weights_are_refused(tmp_path, monkeypatch):
    raw = bytearray(K.WEIGHTS.read_bytes())
    raw[-1] ^= 1
    (tmp_path / "w.npy").write_bytes(raw)
    monkeypatch.setattr(K, "WEIGHTS", tmp_path / "w.npy")
    K._network.cache_clear()
    try:
        with pytest.raises(PrepError):
            K._network()
    finally:
        K._network.cache_clear()


def test_network_equals_a_slow_independent_version():
    """Same layers written again with scipy: dilated correlation, instance normalisation, tanh-GELU."""
    volume = np.random.default_rng(0).random((12, 10, 9), dtype=np.float32)
    numbers = np.load(K.WEIGHTS, allow_pickle=False).astype(np.float64)
    channels, start = [volume.astype(np.float64)], 0
    for layer, dilation in enumerate([16, 8, 4, 2, 1] * 5):
        n = len(channels)
        weights = numbers[start:start + 27 * n * 15].reshape(3, 3, 3, n, 15)
        start += weights.size
        new = []
        for out in range(15):
            total = np.zeros(volume.shape)
            for c, channel in enumerate(channels):
                padded = np.pad(channel, dilation)
                for (x, y, z) in np.ndindex(3, 3, 3):
                    at = [slice(i * dilation, i * dilation + size) for i, size in zip((x, y, z), volume.shape)]
                    total += weights[x, y, z, c, out] * padded[tuple(at)]
            total = (total - total.mean()) / np.sqrt(total.var() + 1e-5)
            new.append(0.5 * total * (1 + np.tanh(np.sqrt(2 / np.pi) * (total + 0.044715 * total ** 3))))
        channels = new
    final, offset = numbers[start:start + 30].reshape(15, 2), numbers[start + 30:]
    scores = [sum(final[c, k] * channels[c] for c in range(15)) + offset[k] for k in (0, 1)]
    np.testing.assert_allclose(K._run(volume), scores[1] - scores[0], atol=2e-3, rtol=2e-3)


def fake_head(size=(90, 100, 80), spacing=2.0):
    z, y, x = np.mgrid[:size[2], :size[1], :size[0]]
    data = 1000.0 * ((x - 45) ** 2 + (y - 50) ** 2 + (z - 40) ** 2 < 36 ** 2)
    image = sitk.GetImageFromArray((data + np.random.default_rng(0).random(data.shape)).astype(np.float32))
    image.SetSpacing([spacing] * 3)
    return image


def test_mask_lands_on_the_grid_of_the_input(monkeypatch):
    """With a stand-in network ("bright is brain") the mask must come back exactly where the ball is."""
    monkeypatch.setattr(K, "_run", lambda volume: volume - 0.5)
    image = fake_head()
    mask = K.on_grid(K.find_brain(image), image)
    assert mask.GetSize() == image.GetSize() and mask.GetOrigin() == image.GetOrigin()
    truth = sitk.GetArrayFromImage(image) > 500
    found = sitk.GetArrayFromImage(mask) > 0
    assert 2 * (truth & found).sum() / (truth.sum() + found.sum()) > 0.97


def test_only_the_largest_piece_counts_and_holes_are_filled(monkeypatch):
    def network(volume):
        score = np.where(volume > 0.5, 1.0, -1.0)
        middle = tuple(n // 2 for n in volume.shape)
        score[middle] = -1.0                         # a hole
        score[:4, :4, :4] = 1.0                      # a separate piece
        return score

    monkeypatch.setattr(K, "_run", network)
    blobs, count = ndimage.label(sitk.GetArrayFromImage(K.find_brain(fake_head())))
    assert count == 1 and ndimage.binary_fill_holes(blobs).sum() == (blobs > 0).sum()


def test_implausible_results_are_refused(monkeypatch):
    monkeypatch.setattr(K, "_run", lambda volume: np.full(volume.shape, -1.0))
    with pytest.raises(PrepError) as error:
        K.find_brain(fake_head())
    assert error.value.code == "no_brain"
    monkeypatch.setattr(K, "_run", lambda volume: volume - 0.5)
    with pytest.raises(PrepError) as error:
        K.find_brain(fake_head(spacing=1.3))         # a ball of 430 cm3 is no adult brain
    assert error.value.code == "brain_volume"
    empty = sitk.Image(64, 64, 64, sitk.sitkFloat32)
    with pytest.raises(PrepError):
        K.find_brain(empty)
