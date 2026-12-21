"""Statistics over the held-out test patients: how sure are we about the averages?

    stats = test_stats("results/segresnet_brats2020/test_per_case.csv")

The mean Dice over 55 patients is an estimate: 55 other patients would give a
slightly different mean. The bootstrap shows how much: draw 55 patients from
our 55 *with replacement* (some twice, some not at all), take the mean, and
repeat many times. The middle 95 % of those means is the 95 % interval.

These numbers describe the group. They are not the model's confidence for one
patient. That is why the number of patients with a poor result is given too.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

from src.brats.data import REGIONS

# A fixed seed: the same file always gives the same interval, on every computer.
SEED = 2026
RESAMPLES = 20_000


def _column(rows: list[dict], name: str) -> list[float]:
    try:
        return [float(row[name]) for row in rows]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Column '{name}' is missing or not a number ({exc}).") from exc


def _bootstrap_ci95(values: np.ndarray, picks: np.ndarray) -> list[float]:
    low, high = np.percentile(values[picks].mean(axis=1), [2.5, 97.5])
    return [float(low), float(high)]


def test_stats(csv_path: str | Path) -> dict:
    """Summarise a ``test_per_case.csv`` written by ``evaluate``. Raises ValueError on a broken file.

    Returns ``{n, seed, regions: {TC|WT|ET: {mean, ci95: [low, high], median,
    below_half, zero, values, hd95_median, hd95_undefined}}}``. ``below_half``
    counts patients with Dice under 0.5 and ``zero`` those with Dice 0 (the
    latter are part of the former). ``hd95_median`` leaves out the
    ``hd95_undefined`` patients, where the region was missed or invented and no
    distance exists: on its own it looks better than the truth.
    """
    with open(csv_path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"No patients in {csv_path}.")

    # Every region uses the same draws, so one draw means "the same 55 patients" throughout.
    picks = np.random.default_rng(SEED).integers(0, len(rows), size=(RESAMPLES, len(rows)))
    regions = {}
    for region in REGIONS:
        values = np.array(_column(rows, f"dice_{region}"))
        if not ((values >= 0) & (values <= 1)).all():        # also catches NaN
            raise ValueError(f"Dice {region} has values outside 0..1 in {csv_path}.")
        distances = _column(rows, f"hd95_{region}")
        defined = [d for d in distances if math.isfinite(d)]
        regions[region] = {
            "mean": float(values.mean()),
            "ci95": _bootstrap_ci95(values, picks),
            "median": float(np.median(values)),
            "below_half": int((values < 0.5).sum()),
            "zero": int((values == 0).sum()),
            "values": values.tolist(),
            "hd95_median": float(np.median(defined)) if defined else None,
            "hd95_undefined": len(distances) - len(defined),
        }
    return {"n": len(rows), "seed": SEED, "regions": regions}


test_stats.__test__ = False     # the name starts with "test_", but it is not a pytest test
