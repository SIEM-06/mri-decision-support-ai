"""Training-time changes made on the GPU: geometry, scanner-like intensity changes, hidden sequences.

Every function takes a ``torch.Generator``, so the same seed gives the same
result. Shapes: images are (B, 4, H, W, D), labels (B, H, W, D) with the
BraTS values 0, 1, 2, 4.
"""

from __future__ import annotations

import itertools
import math

import torch
import torch.nn.functional as F

from src.brats.data import MODALITIES


def modality_subsets() -> list[tuple[str, ...]]:
    """All 15 non-empty combinations of the four sequences: the full set first, single sequences last."""
    return [c for size in range(len(MODALITIES), 0, -1) for c in itertools.combinations(MODALITIES, size)]


def _uniform(generator: torch.Generator, low: float = 0.0, high: float = 1.0) -> float:
    return low + (high - low) * torch.rand((), generator=generator, device=generator.device).item()


def drop_modalities(image: torch.Tensor, probability: float, generator: torch.Generator) -> torch.Tensor:
    """Hide sequences from some patients of the batch, by filling their channel with zeros.

    With ``probability`` a patient loses at least one sequence; which ones is a
    fair draw among the 14 incomplete combinations. The combination with nothing
    left is not on the list, so at least one sequence always remains.
    """
    if probability <= 0:
        return image
    incomplete = modality_subsets()[1:]
    image = image.clone()
    for sample in image:
        if _uniform(generator) < probability:
            kept = incomplete[int(torch.randint(len(incomplete), (), generator=generator, device=generator.device))]
            for channel, modality in enumerate(MODALITIES):
                if modality not in kept:
                    sample[channel] = 0.0
    return image


def label_to_regions(label: torch.Tensor) -> torch.Tensor:
    """(B, H, W, D) label values -> (B, 3, H, W, D) float masks TC, WT, ET (as in ``brats_labels_to_regions``)."""
    enhancing = (label == 4) | (label == 3)
    core = (label == 1) | enhancing
    whole = core | (label == 2)
    return torch.stack([core, whole, enhancing], dim=1).float()


def _rotation(angles: list[float]) -> torch.Tensor:
    matrix = torch.eye(3)
    for (a, b), angle in zip(((1, 2), (0, 2), (0, 1)), angles):
        turn = torch.eye(3)
        turn[a, a] = turn[b, b] = math.cos(angle)
        turn[a, b], turn[b, a] = -math.sin(angle), math.sin(angle)
        matrix = matrix @ turn
    return matrix


def centre_crop(volume: torch.Tensor, size) -> torch.Tensor:
    starts = [(n - s) // 2 for n, s in zip(volume.shape[-3:], size)]
    return volume[(..., *(slice(a, a + s) for a, s in zip(starts, size)))]


def random_geometry(image, regions, roi_size, generator, probability=0.5, max_degrees=15.0, zoom=(0.85, 1.2)):
    """Rotate and scale each patient a little, cut the middle ``roi_size`` box, mirror along random axes.

    Image and masks move together. Masks are interpolated and cut at one half,
    which keeps ET inside TC inside WT.
    """
    size = tuple(int(s) for s in roi_size)
    images, masks = [], []
    for x, y in zip(image, regions):
        if _uniform(generator) < probability:
            angles = [math.radians(_uniform(generator, -max_degrees, max_degrees)) for _ in range(3)]
            matrix = _rotation(angles) / _uniform(generator, *zoom)      # output position -> input position
            axes = [torch.arange(s, dtype=torch.float32) - (s - 1) / 2 for s in size]
            points = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1) @ matrix.T
            # From voxels around the centre to grid_sample's -1..1 (centre of first to centre of last voxel);
            # grid_sample wants the last axis first.
            extent = torch.tensor([max(n - 1, 1) / 2 for n in x.shape[-3:]])
            # centre_crop takes the lower middle when sizes differ by an odd number; follow it.
            shift = torch.tensor([((n - s) // 2) + (s - 1) / 2 - (n - 1) / 2 for n, s in zip(x.shape[-3:], size)])
            grid = ((points + shift) / extent).flip(-1).unsqueeze(0).to(x.device)
            inside = (x != 0).any(dim=0, keepdim=True).float()
            stack = torch.cat([x, inside, y]).unsqueeze(0)
            moved = F.grid_sample(stack, grid, mode="bilinear", padding_mode="zeros", align_corners=True)[0]
            channels = x.shape[0]
            x = moved[:channels] * (moved[channels : channels + 1] > 0.5)      # the air stays exactly 0
            y = (moved[channels + 1 :] > 0.5).float()
        else:
            x, y = centre_crop(x, size), centre_crop(y, size)
        flips = [axis for axis in (1, 2, 3) if _uniform(generator) < 0.5]
        if flips:
            x, y = torch.flip(x, flips), torch.flip(y, flips)
        images.append(x)
        masks.append(y)
    return torch.stack(images), torch.stack(masks)


def _blur(volume: torch.Tensor, sigma: float) -> torch.Tensor:
    radius = max(1, math.ceil(3 * sigma))
    steps = torch.arange(-radius, radius + 1, dtype=volume.dtype, device=volume.device)
    kernel = torch.exp(-0.5 * (steps / sigma) ** 2)
    kernel = kernel / kernel.sum()
    out = volume[None, None]
    for axis in range(3):
        shape, padding = [1, 1, 1, 1, 1], [0, 0, 0]
        shape[2 + axis], padding[axis] = len(kernel), radius
        out = F.conv3d(out, kernel.view(shape), padding=padding)
    return out[0, 0]


def random_intensity(image: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Make the same brain look as if another scanner had taken it; each sequence on its own.

    Contrast, brightness, gamma, blur, thick slices and noise, each only
    sometimes. Air (exactly 0) stays 0, as in a skull-stripped scan. Values are
    in standard deviations, because the scans are normalised.
    """
    image = image.clone()
    for sample in image:
        for channel in range(sample.shape[0]):
            volume = sample[channel]
            inside = volume != 0
            if not inside.any():
                continue
            if _uniform(generator) < 0.5:
                volume = volume * _uniform(generator, 0.75, 1.25) + _uniform(generator, -0.2, 0.2)
            if _uniform(generator) < 0.3:
                low, high = volume[inside].min(), volume[inside].max()
                span = (high - low).clamp_min(1e-6)
                scaled = ((volume - low) / span).clamp(0, 1)
                volume = scaled ** _uniform(generator, 0.7, 1.5) * span + low
            if _uniform(generator) < 0.2:
                volume = _blur(volume, _uniform(generator, 0.5, 1.0))
            if _uniform(generator) < 0.25:
                # A scan taken with thicker voxels along one or more axes, then resampled to 1 mm.
                factor = [_uniform(generator, 0.4, 1.0) for _ in range(3)]
                small = [max(1, round(n * f)) for n, f in zip(volume.shape, factor)]
                coarse = F.interpolate(volume[None, None], size=small, mode="nearest-exact")
                volume = F.interpolate(coarse, size=volume.shape, mode="trilinear", align_corners=False)[0, 0]
            if _uniform(generator) < 0.2:
                noise = torch.randn(volume.shape, generator=generator, device=volume.device, dtype=volume.dtype)
                volume = volume + noise * _uniform(generator, 0.0, 0.25)
            sample[channel] = volume * inside
    return image


@torch.no_grad()
def augment_batch(image, label, roi_size, generator, strong: bool, modality_dropout: float):
    """Turn a batch of oversized patches into (image, region masks) of ``roi_size``, ready for the model."""
    image, regions = image.float(), label_to_regions(label)
    image, regions = random_geometry(image, regions, roi_size, generator, probability=0.5 if strong else 0.0)
    if strong:
        image = random_intensity(image, generator)
    return drop_modalities(image, modality_dropout, generator), regions
