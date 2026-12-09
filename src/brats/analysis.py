"""Turn a predicted label map into numbers and a sentence a radiologist can use.

Everything here is plain measurement on the mask: counting voxels, measuring
distances, comparing sides. No AI is involved after the segmentation itself,
so every number can be checked by hand.
"""

from __future__ import annotations

import nibabel as nib
import numpy as np

from src.brats.data import REGIONS, brats_labels_to_regions

# If at least this share of the tumour lies on the smaller side, we say it
# crosses the midline. A few stray voxels should not trigger the flag.
MIDLINE_FRACTION = 0.05


def _axis_toward(affine: np.ndarray, letters: str) -> tuple[int, str]:
    """Find which array axis runs along an anatomical direction.

    ``nib.aff2axcodes`` reads the affine and returns e.g. ('L', 'P', 'S'):
    "index 0 grows toward the patient's Left, index 1 toward Posterior,
    index 2 toward Superior". We look up the axis whose code is in ``letters``.
    """
    codes = nib.aff2axcodes(affine)
    for axis, code in enumerate(codes):
        if code in letters:
            return axis, code
    raise ValueError(f"Cannot find an axis along {letters} in orientation {codes}")


def _diameters(mask2d: np.ndarray, spacing: tuple[float, float]) -> tuple[float, float]:
    """Longest diameter of a 2D region and its extent perpendicular to it, in mm."""
    padded = np.pad(mask2d, 1)
    inner = padded[1:-1, 1:-1]
    # A boundary pixel has at least one of its 4 neighbours outside the region.
    all_neighbours_inside = padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
    boundary = inner & ~all_neighbours_inside
    points = np.argwhere(boundary).astype(np.float64) * np.asarray(spacing)
    if len(points) > 1500:  # keep the pairwise step small on huge outlines
        points = points[:: int(np.ceil(len(points) / 1500))]
    if len(points) < 2:
        return float(max(spacing)), float(min(spacing))

    diff = points[:, None, :] - points[None, :, :]
    dist = np.sqrt((diff**2).sum(axis=-1))
    a, b = np.unravel_index(np.argmax(dist), dist.shape)
    long_mm = float(dist[a, b])

    direction = (points[b] - points[a]) / long_mm
    perpendicular = np.array([-direction[1], direction[0]])
    projection = points @ perpendicular
    short_mm = float(projection.max() - projection.min())
    return long_mm, short_mm


def analyze_segmentation(
    labels: np.ndarray, affine: np.ndarray, brain_mask: np.ndarray | None = None
) -> dict:
    """Measure a BraTS label map (0, 1, 2, 4).

    Args:
        labels: (H, W, D) label map on the scan's voxel grid.
        affine: the scan's 4x4 affine (voxel index -> scanner millimetres).
        brain_mask: optional (H, W, D) bool mask of brain voxels; used only to
            locate the midline. Without it the middle of the array is used.

    Returns a dict:
        has_tumor        bool
        volumes_cm3      {"TC", "WT", "ET"}
        diameters_mm     {"long", "short", "slice_index", "num_slices"} or None
        side             "left" | "right" | None   (patient's side, approximate)
        crosses_midline  bool | None               (approximate)
        key_voxel        [i, j, k] inside the tumour on its largest axial slice, or None
        key_mm           the same point in scanner millimetres, or None
    """
    labels = np.asarray(labels)
    affine = np.asarray(affine, dtype=np.float64)
    spacing = nib.affines.voxel_sizes(affine)
    regions = brats_labels_to_regions(labels).astype(bool)
    whole = regions[1]

    voxel_mm3 = float(np.prod(spacing))
    volumes = {name: float(mask.sum()) * voxel_mm3 / 1000.0 for name, mask in zip(REGIONS, regions)}

    if not whole.any():
        return {
            "has_tumor": False, "volumes_cm3": volumes, "diameters_mm": None,
            "side": None, "crosses_midline": None, "key_voxel": None, "key_mm": None,
        }

    # ---- largest axial cross-section ----------------------------------
    # Axial slices are stacked along the superior-inferior axis.
    si_axis, _ = _axis_toward(affine, "SI")
    in_plane = [a for a in range(3) if a != si_axis]
    areas = whole.sum(axis=tuple(in_plane))
    key_slice = int(np.argmax(areas))
    slice_mask = np.take(whole, key_slice, axis=si_axis)
    long_mm, short_mm = _diameters(slice_mask, (spacing[in_plane[0]], spacing[in_plane[1]]))

    # A point to jump to: the tumour pixel nearest the centre of that slice's region.
    pixels = np.argwhere(slice_mask)
    centre = pixels.mean(axis=0)
    nearest = pixels[np.argmin(((pixels - centre) ** 2).sum(axis=1))]
    key_voxel = [0, 0, 0]
    key_voxel[si_axis] = key_slice
    key_voxel[in_plane[0]], key_voxel[in_plane[1]] = int(nearest[0]), int(nearest[1])
    key_mm = (affine @ np.array([*key_voxel, 1.0]))[:3]

    # ---- side and midline ---------------------------------------------
    lr_axis, lr_code = _axis_toward(affine, "LR")
    if brain_mask is not None and np.asarray(brain_mask).any():
        occupied = np.flatnonzero(np.asarray(brain_mask).any(axis=tuple(a for a in range(3) if a != lr_axis)))
        midline = (occupied[0] + occupied[-1]) / 2.0
    else:
        midline = (labels.shape[lr_axis] - 1) / 2.0
    per_index = whole.sum(axis=tuple(a for a in range(3) if a != lr_axis))
    index = np.arange(len(per_index))
    low, high = float(per_index[index < midline].sum()), float(per_index[index > midline].sum())
    # lr_code tells which way the index grows: 'L' means higher index = patient's left.
    left, right = (high, low) if lr_code == "L" else (low, high)
    total = max(left + right, 1.0)

    return {
        "has_tumor": True,
        "volumes_cm3": volumes,
        "diameters_mm": {
            "long": long_mm, "short": short_mm,
            "slice_index": key_slice, "num_slices": int(labels.shape[si_axis]),
        },
        "side": "left" if left >= right else "right",
        "crosses_midline": bool(min(left, right) / total >= MIDLINE_FRACTION),
        "key_voxel": key_voxel,
        "key_mm": [float(v) for v in key_mm],
    }


def _tr(value: float, digits: int = 1) -> str:
    """Format a number the Turkish way: decimal comma."""
    return f"{value:.{digits}f}".replace(".", ",")


def summary_sentence(analysis: dict) -> str:
    """A fixed-template Turkish summary built only from the measured numbers."""
    if not analysis["has_tumor"]:
        return "Model bu çalışmada tümör bölgesi işaretlemedi."

    v, d = analysis["volumes_cm3"], analysis["diameters_mm"]
    side = "Sol" if analysis["side"] == "left" else "Sağ"
    parts = [f"{side} hemisferde kitle."]
    if v["ET"] > 0:
        parts.append(
            f"Tüm tümör {_tr(v['WT'])} cm³; çekirdek {_tr(v['TC'])} cm³, kontrast tutan {_tr(v['ET'])} cm³."
        )
    else:
        parts.append(f"Tüm tümör {_tr(v['WT'])} cm³; çekirdek {_tr(v['TC'])} cm³. Kontrast tutan bölge işaretlenmedi.")
    parts.append(
        f"En geniş aksiyel çap {_tr(d['long'], 0)} × {_tr(d['short'], 0)} mm "
        f"(kesit {d['slice_index'] + 1}/{d['num_slices']})."
    )
    parts.append("Orta hattı geçiyor." if analysis["crosses_midline"] else "Orta hattı geçmiyor.")
    return " ".join(parts)
