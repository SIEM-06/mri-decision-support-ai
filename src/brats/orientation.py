"""Bring a scan into the axis order the model was trained on, and bring the mask back.

A NIfTI file may store the same head with any axis order: index 0 can grow
toward the patient's Left or Right, the slices can come first or last. The
affine says which. BraTS files are all LPS (index 0 grows toward Left, 1
toward Posterior, 2 toward Superior), so that is the only layout the model
knows; a head stored differently looks turned or mirrored to it and is
segmented worse.

Only whole axes are flipped or swapped here. No voxel is interpolated, so the
step can be undone exactly.
"""

from __future__ import annotations

import nibabel as nib
import numpy as np
from nibabel.orientations import apply_orientation, axcodes2ornt, inv_ornt_aff, io_orientation, ornt_transform

LPS = ("L", "P", "S")


def _ornt_to_lps(affine: np.ndarray) -> np.ndarray:
    stored = io_orientation(affine)
    if np.isnan(stored).any():
        raise ValueError("The affine does not say how the axes lie in the patient.")
    return ornt_transform(stored, axcodes2ornt(LPS))


def to_lps(data: np.ndarray, affine: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (data in LPS order, matching affine). LPS input comes back unchanged."""
    ornt = _ornt_to_lps(affine)
    return apply_orientation(data, ornt), affine @ inv_ornt_aff(ornt, data.shape)


def from_lps(data: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """Undo :func:`to_lps`: put an LPS array back on the grid described by ``affine``."""
    back = ornt_transform(axcodes2ornt(LPS), io_orientation(affine))
    # Flips give views with negative steps; copy so every library accepts the array.
    return np.ascontiguousarray(apply_orientation(data, back))


def lps_spacing(affine: np.ndarray) -> tuple[float, float, float]:
    """Voxel side lengths (mm) in LPS axis order."""
    _, lps_affine = to_lps(np.empty((1, 1, 1), dtype=np.uint8), affine)
    return tuple(float(s) for s in nib.affines.voxel_sizes(lps_affine))
