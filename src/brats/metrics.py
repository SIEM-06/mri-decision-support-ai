"""Segmentation quality (Dice) and tumour size (volume) measurements."""

from __future__ import annotations

import numpy as np

from src.brats.data import REGIONS


def dice_per_region(pred: np.ndarray, target: np.ndarray) -> list[float]:
    """Dice score for each channel of two binary masks shaped (C, ...).

    Dice = 2 * overlap / (size of prediction + size of truth).
    1.0 means a perfect match, 0.0 means no overlap at all.

    If a region is absent in both prediction and truth the score is 1.0
    (correctly found nothing); if the model invents a region that is not
    there, the score is 0.0. This is the BraTS convention.
    """
    pred = np.asarray(pred).astype(bool)
    target = np.asarray(target).astype(bool)
    if pred.shape != target.shape:
        raise ValueError(f"Shape mismatch: {pred.shape} vs {target.shape}")

    scores = []
    for p, t in zip(pred, target):
        total = int(p.sum()) + int(t.sum())
        if total == 0:
            scores.append(1.0)
        else:
            scores.append(2.0 * int((p & t).sum()) / total)
    return scores


def region_volumes_cm3(regions: np.ndarray, spacing_mm: tuple[float, float, float]) -> dict[str, float]:
    """Volume of each region (TC, WT, ET) in cubic centimetres.

    volume = number of voxels * size of one voxel. 1 cm3 = 1000 mm3.
    """
    regions = np.asarray(regions).astype(bool)
    voxel_mm3 = float(np.prod(spacing_mm))
    return {name: float(mask.sum()) * voxel_mm3 / 1000.0 for name, mask in zip(REGIONS, regions)}
