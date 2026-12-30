"""Find the same scan in another edition of a data set, by looking at the picture instead of trusting a name.

BraTS renumbered its patients in 2021 and published no table from the 2020 numbers. Our 55 test patients must not
train version 4, so each one has to be recognised. An identical scan correlates with itself at 1.00, voxel by voxel;
the nearest stranger stays far below (0.37 in our check). Anything in between is reported as not found.
"""

from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

SAME = 0.95             # at least this alike to be the same scan
STRANGER = 0.80         # and nobody else may come this close
SHORTLIST = 8
_BLOCK = 8


def read_volume(path: str | Path) -> np.ndarray:
    import nibabel as nib

    return np.asarray(nib.as_closest_canonical(nib.load(path)).dataobj, dtype=np.float32)


def fingerprint(volume: np.ndarray) -> np.ndarray:
    """A coarse, brightness-independent picture of the scan as one unit vector."""
    size = [n // _BLOCK for n in volume.shape]
    cut = volume[tuple(slice(0, n * _BLOCK) for n in size)]
    small = cut.reshape(size[0], _BLOCK, size[1], _BLOCK, size[2], _BLOCK).mean((1, 3, 5)).ravel()
    small = small - small.mean()
    return small / (np.linalg.norm(small) or 1.0)


def likeness(a: np.ndarray, b: np.ndarray) -> float:
    """Voxel by voxel correlation where both scans have brain; -1 if they are not on the same grid."""
    if a.shape != b.shape:
        return -1.0
    both = (a > 0) & (b > 0)
    if both.sum() < 1000 or not a[both].std() or not b[both].std():
        return -1.0
    return float(np.corrcoef(a[both], b[both])[0, 1])


def find_same(wanted: Mapping[str, str | Path], candidates: Mapping[str, str | Path], workers: int = 4) -> dict[str, dict]:
    """For every wanted scan: ``match`` (a candidate's name or None), its likeness and that of the runner-up."""
    names = sorted(candidates)
    with ThreadPoolExecutor(workers) as pool:
        prints = np.stack(list(pool.map(lambda n: fingerprint(read_volume(candidates[n])), names)))

        def look(item) -> tuple[str, dict]:
            name, path = item
            volume = read_volume(path)
            near = np.argsort(-(prints @ fingerprint(volume)))[:SHORTLIST]
            scores = sorted(((likeness(volume, read_volume(candidates[names[i]])), names[i]) for i in near), reverse=True)
            best, second = scores[0], scores[1] if len(scores) > 1 else (-1.0, None)
            sure = best[0] >= SAME and second[0] < STRANGER
            return name, {"match": best[1] if sure else None, "likeness": round(best[0], 4),
                          "nearest": best[1], "runner_up": round(second[0], 4)}

        return dict(pool.map(look, sorted(wanted.items())))
