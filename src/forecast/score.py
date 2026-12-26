"""Compare a forecast of the next scan with the simplest one: nothing changes.

Rules, fixed before any data was seen: docs/superpowers/specs/2026-12-26-buyume-tahmini-tasarim.md
"""

from __future__ import annotations

import hashlib
from collections import defaultdict

import numpy as np
from scipy import ndimage

from src.brats.paired import bootstrap_mean


def split_of(patient: str) -> str:
    """"dev" (60 %), "select" (20 %) or "test" (20 %). Depends on the patient's id only, so it can never drift."""
    share = int(hashlib.sha256(f"neurascan-forecast-1:{patient}".encode()).hexdigest()[:8], 16) / 2**32
    return "dev" if share < 0.6 else "select" if share < 0.8 else "test"


def dice(a: np.ndarray, b: np.ndarray) -> float | None:
    """Overlap of two masks; None when both are empty, because then there is nothing to forecast."""
    total = int(a.sum()) + int(b.sum())
    return None if total == 0 else 2.0 * int((a & b).sum()) / total


def signed_distance(mask: np.ndarray, spacing: tuple[float, float, float]) -> np.ndarray:
    """Distance (mm) to the edge of the mask: positive outside, negative inside. The edge lies between voxels."""
    if not mask.any():
        return np.full(mask.shape, np.inf)
    if mask.all():
        return np.full(mask.shape, -np.inf)
    half = min(spacing) / 2
    outside = ndimage.distance_transform_edt(~mask, sampling=spacing)
    inside = ndimage.distance_transform_edt(mask, sampling=spacing)
    return np.where(mask, half - inside, outside - half)


def shift_edge(mask: np.ndarray, spacing: tuple[float, float, float], mm: float, brain: np.ndarray) -> np.ndarray:
    """Move the edge outward by ``mm`` (inward when negative), but never out of the brain."""
    if mm == 0:
        return mask.copy()
    return (signed_distance(mask, spacing) <= mm) & (brain | mask)


def shift_to_volume(mask: np.ndarray, spacing: tuple[float, float, float], cm3: float, brain: np.ndarray) -> np.ndarray:
    """Grow or shrink the mask evenly until it has (nearly) the given volume."""
    if not mask.any():
        return mask.copy()
    allowed = brain | mask
    wanted = int(round(max(cm3, 0.0) * 1000 / float(np.prod(spacing))))
    # Whole shells of voxels share one distance. Among them, those with more tumour around go first.
    nearby = ndimage.gaussian_filter(mask.astype(np.float64), [2.0 / s for s in spacing])
    distance = np.where(allowed, signed_distance(mask, spacing) - 1e-3 * nearby, np.inf)
    wanted = min(wanted, int(allowed.sum()))
    if wanted == 0:
        return np.zeros_like(mask)
    return distance <= np.partition(distance.ravel(), wanted - 1)[wanted - 1]


def compare(rows: list[dict]) -> dict:
    """Forecast minus "no change" over patients.

    ``rows``: one per pair of scans, with patient, dice, dice_same, volume_error, volume_error_same (cm3, absolute).
    A patient with many scans counts once: the pairs are averaged per patient first.
    """
    result = {"pairs": len(rows), "pairs_without_region": sum(r["dice"] is None for r in rows)}
    for name, new, old in (("dice", "dice", "dice_same"), ("volume_error_cm3", "volume_error", "volume_error_same")):
        per_patient = defaultdict(list)
        for r in rows:
            if (r[new] is None) != (r[old] is None):
                raise ValueError(f"{r['patient']}: only one of {new} and {old} is defined.")
            if r[new] is not None:
                per_patient[r["patient"]].append((r[new], r[old]))
        if not per_patient:
            raise ValueError(f"No pair has a value for {name}.")
        means = np.array([np.mean(v, axis=0) for v in per_patient.values()])
        result[name] = {"patients": len(means), "forecast": float(means[:, 0].mean()),
                        "no_change": float(means[:, 1].mean()), "difference": bootstrap_mean(means[:, 0] - means[:, 1])}
    return result


def passes(result: dict, interval_coverage: float) -> bool:
    """The decision rule of the study. ``interval_coverage``: share of test patients inside the 80 % volume range."""
    return (result["dice"]["difference"]["ci95"][0] > 0
            and result["volume_error_cm3"]["difference"]["ci95"][0] <= 0
            and 0.70 <= interval_coverage <= 0.90)
