"""Preprocessing and augmentation: files on disk -> tensors the model can use."""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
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

from src.brats.data import MODALITIES, brats_labels_to_regions
from src.brats.orientation import to_lps

MODALITY_LABELS = {"flair": "FLAIR", "t1": "T1", "t1ce": "T1ce", "t2": "T2"}


class InputError(ValueError):
    """The scans cannot be analysed. The message is Turkish because the user sees it."""


class LoadLPSd(MapTransform):
    """Read NIfTI files as float32, turned into LPS order: one path or a list -> (C, H, W, D).

    ``None`` in a list means "this sequence was not acquired": its channel is all
    zeros, exactly what the model saw when training hid a sequence from it.

    One NaN or infinite voxel would turn the whole normalised sequence into NaN,
    and "NaN > 0.5" is false everywhere: the model would silently report "no
    tumour". So such a file is refused here.
    """

    def __call__(self, data):
        d = dict(data)
        for key in self.key_iterator(d):
            paths = [d[key]] if isinstance(d[key], (str, Path)) else list(d[key])
            volumes = {i: self._read(p, self._name(i, len(paths), p)) for i, p in enumerate(paths) if p is not None}
            if not volumes:
                raise InputError("En az bir sekans gerekli; hiçbiri verilmedi.")
            shapes = [v.shape for v in volumes.values()]
            if len(set(shapes)) != 1:
                raise InputError(
                    "Dört sekansın boyutları aynı olmalı: " + ", ".join(str(s) for s in shapes) + "."
                )
            stacked = np.zeros((len(paths), *shapes[0]), dtype=np.float32)
            for i, volume in volumes.items():
                stacked[i] = volume
            d[key] = torch.from_numpy(stacked)
        return d

    @staticmethod
    def _name(index: int, count: int, path) -> str:
        return MODALITY_LABELS[MODALITIES[index]] if count == len(MODALITIES) else Path(path).name

    @staticmethod
    def _read(path, name: str) -> np.ndarray:
        image = nib.load(str(path))
        if len(image.shape) != 3:
            raise InputError(f"{name} dosyası 3 boyutlu bir hacim değil (boyut: {image.shape}).")
        # A value too large for float32 becomes infinite, which the check below reports.
        with np.errstate(over="ignore"):
            volume = np.asanyarray(image.dataobj).astype(np.float32)
        if not np.isfinite(volume).all():
            raise InputError(f"{name} dosyasında geçersiz (NaN ya da sonsuz) voksel değeri var; bu dosya analiz edilemez.")
        try:
            return to_lps(volume, image.affine)[0]
        except (ValueError, np.linalg.LinAlgError):
            raise InputError(f"{name} dosyasının konum bilgisi (affine) bozuk; yönü anlaşılamıyor.") from None


class BratsLabelsToRegionsd(MapTransform):
    """Replace the (1, H, W, D) label map with the (3, H, W, D) TC/WT/ET masks."""

    def __call__(self, data):
        d = dict(data)
        for key in self.key_iterator(d):
            label = torch.as_tensor(d[key])[0].cpu().numpy()
            d[key] = torch.from_numpy(brats_labels_to_regions(label)).float()
        return d


def _regions_and_normalize(keys: list[str]) -> list:
    steps = [BratsLabelsToRegionsd(keys="label")] if "label" in keys else []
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
            # Read the NIfTI files. The 4 modality files are stacked into one array.
            LoadImaged(keys=keys),
            # Put channels first: image -> (4, H, W, D), label -> (1, H, W, D).
            EnsureChannelFirstd(keys=keys),
            *_regions_and_normalize(keys),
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
    """Validation / test / prediction pipeline: no cropping, no randomness.

    Every scan is turned into LPS, the layout of the training files, so the
    result does not depend on how a file happens to be stored. The output is
    therefore on the LPS grid; ``orientation.from_lps`` brings a mask back.
    """
    keys = ["image", "label"] if with_label else ["image"]
    return Compose([LoadLPSd(keys=keys), *_regions_and_normalize(keys), EnsureTyped(keys=keys, track_meta=False)])
