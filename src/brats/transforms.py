"""Preprocessing and augmentation: files on disk -> tensors the model can use."""

from __future__ import annotations

import torch
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    EnsureTyped,
    LoadImaged,
    MapTransform,
    NormalizeIntensityd,
    RandFlipd,
    RandScaleIntensityd,
    RandShiftIntensityd,
    RandSpatialCropd,
    SpatialPadd,
)

from src.brats.data import brats_labels_to_regions


class BratsLabelsToRegionsd(MapTransform):
    """Replace the (1, H, W, D) label map with the (3, H, W, D) TC/WT/ET masks."""

    def __call__(self, data):
        d = dict(data)
        for key in self.key_iterator(d):
            label = torch.as_tensor(d[key])[0].cpu().numpy()
            d[key] = torch.from_numpy(brats_labels_to_regions(label)).float()
        return d


def _load_and_normalize(keys: list[str]) -> list:
    steps = [
        # Read the NIfTI files. The 4 modality files are stacked into one array.
        LoadImaged(keys=keys),
        # Put channels first: image -> (4, H, W, D), label -> (1, H, W, D).
        EnsureChannelFirstd(keys=keys),
    ]
    if "label" in keys:
        steps.append(BratsLabelsToRegionsd(keys="label"))
    steps.append(
        # MRI intensities have no fixed unit (unlike CT), so each scan is
        # rescaled to mean 0 / std 1, per modality, using only brain voxels
        # (nonzero=True ignores the black background).
        NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True)
    )
    return steps


def train_transforms(roi_size: tuple[int, int, int]) -> Compose:
    """Training pipeline: load, normalise, then random crop + augmentations.

    Augmentation shows the model slightly different versions of each patient
    every epoch, which reduces memorising (overfitting) on a small dataset.
    """
    keys = ["image", "label"]
    return Compose(
        [
            *_load_and_normalize(keys),
            SpatialPadd(keys=keys, spatial_size=roi_size),  # only if scan < roi
            # A whole scan is too big for the GPU; train on a random 3D patch.
            RandSpatialCropd(keys=keys, roi_size=roi_size, random_size=False),
            # Brains are roughly symmetric: mirrored brains are still valid brains.
            RandFlipd(keys=keys, prob=0.5, spatial_axis=0),
            RandFlipd(keys=keys, prob=0.5, spatial_axis=1),
            RandFlipd(keys=keys, prob=0.5, spatial_axis=2),
            # Different scanners give different brightness/contrast.
            RandScaleIntensityd(keys="image", factors=0.1, prob=1.0),
            RandShiftIntensityd(keys="image", offsets=0.1, prob=1.0),
            EnsureTyped(keys=keys, track_meta=False),
        ]
    )


def eval_transforms(with_label: bool = True) -> Compose:
    """Validation / test / prediction pipeline: no cropping, no randomness."""
    keys = ["image", "label"] if with_label else ["image"]
    return Compose([*_load_and_normalize(keys), EnsureTyped(keys=keys, track_meta=False)])
