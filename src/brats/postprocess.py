"""Clean up a predicted segmentation before it is saved or scored.

The model decides voxel by voxel, so it sometimes marks a few isolated
voxels far from the tumour (noise, a bright vessel, an artefact). Real
tumour regions are connected blobs of many voxels. Removing very small
blobs ("connected components") is a common, simple clean-up step.

It is OFF by default (``min_voxels=0``): it can also delete a real but tiny
lesion, so only turn it on after checking on validation patients that it
helps, and report that it was used.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from src.brats.data import enforce_nesting

# 26-connectivity: voxels that touch by a face, an edge or a corner count as
# one blob. This is the most generous choice, so fewer voxels are removed.
_CONNECTIVITY = ndimage.generate_binary_structure(rank=3, connectivity=3)


def remove_small_components(mask: np.ndarray, min_voxels: int) -> np.ndarray:
    """Drop every connected blob of a 3D yes/no mask smaller than ``min_voxels``.

    Returns a new bool mask; blobs with at least ``min_voxels`` voxels are
    kept unchanged. ``min_voxels <= 1`` keeps everything.
    """
    mask = np.asarray(mask).astype(bool)
    if mask.ndim != 3:
        raise ValueError(f"Expected a 3D mask, got shape {mask.shape}")
    if min_voxels <= 1 or not mask.any():
        return mask.copy()

    # label() gives every blob its own number 1, 2, 3, ... (0 = background).
    blobs, count = ndimage.label(mask, structure=_CONNECTIVITY)
    # bincount()[n] = how many voxels carry number n.
    sizes = np.bincount(blobs.ravel(), minlength=count + 1)
    keep = sizes >= min_voxels
    keep[0] = False  # background is never "kept" as tumour
    return keep[blobs]


def postprocess_regions(regions: np.ndarray, min_component_voxels: int = 0) -> np.ndarray:
    """Nest the regions (ET in TC in WT) and optionally remove small blobs.

    Args:
        regions: (3, H, W, D) yes/no masks in the order TC, WT, ET.
        min_component_voxels: blobs smaller than this are removed from each
            region separately. 0 (default) only enforces nesting.

    Returns (3, H, W, D) uint8 masks, always nested.

    Order of steps, and why nesting still holds at the end:
      1. nest first, so every TC blob lies inside one WT blob, and every
         ET blob inside one TC blob;
      2. clean each region on its own;
      3. nest again. A WT blob that was removed was smaller than the limit,
         so the TC/ET voxels inside it were in blobs smaller than the limit
         too and are already gone; this last step is a safety net.
    """
    regions = enforce_nesting(regions)
    if min_component_voxels <= 0:
        return regions
    cleaned = np.stack([remove_small_components(r, min_component_voxels) for r in regions])
    return enforce_nesting(cleaned)
