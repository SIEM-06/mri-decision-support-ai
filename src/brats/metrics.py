"""Segmentation quality (Dice, HD95) and tumour size (volume) measurements."""

from __future__ import annotations

import math

import numpy as np
import torch
from monai.metrics import compute_hausdorff_distance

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


def hd95_per_region(
    pred: np.ndarray, target: np.ndarray, spacing_mm: tuple[float, float, float]
) -> list[float]:
    """95th-percentile Hausdorff distance (HD95) in millimetres for each channel of (C, H, W, D) masks.

    Dice tells how much two masks overlap; HD95 tells how far apart their
    outlines are. For every point on the edge of one mask we measure the
    distance to the nearest edge point of the other mask (both ways), then
    take the 95th percentile of those distances. 0 mm is a perfect match;
    lower is better. The 95th percentile (instead of the maximum) keeps one
    stray voxel from dominating the score.

    Empty masks have no outline, so HD95 needs a rule for them:
      * both empty (correctly found nothing)  -> 0.0
      * exactly one empty (missed a region, or invented one) -> NaN,
        meaning "not defined". Callers count these separately instead of
        hiding them inside an average. (Dice already scores such a case 0.)
    """
    pred = np.asarray(pred).astype(bool)
    target = np.asarray(target).astype(bool)
    if pred.shape != target.shape:
        raise ValueError(f"Shape mismatch: {pred.shape} vs {target.shape}")

    scores = []
    for p, t in zip(pred, target):
        if not p.any() and not t.any():
            scores.append(0.0)
        elif not p.any() or not t.any():
            scores.append(math.nan)
        else:
            # MONAI expects (batch, channel, H, W, D) tensors; spacing turns
            # voxel steps into millimetres (voxels need not be 1 mm cubes).
            distance = compute_hausdorff_distance(
                torch.from_numpy(p)[None, None],
                torch.from_numpy(t)[None, None],
                include_background=True,
                percentile=95,
                spacing=[float(s) for s in spacing_mm],
            )
            scores.append(float(distance.item()))
    return scores


def region_volumes_cm3(regions: np.ndarray, spacing_mm: tuple[float, float, float]) -> dict[str, float]:
    """Volume of each region (TC, WT, ET) in cubic centimetres.

    volume = number of voxels * size of one voxel. 1 cm3 = 1000 mm3.
    """
    regions = np.asarray(regions).astype(bool)
    voxel_mm3 = float(np.prod(spacing_mm))
    return {name: float(mask.sum()) * voxel_mm3 / 1000.0 for name, mask in zip(REGIONS, regions)}
