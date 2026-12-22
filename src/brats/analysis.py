"""Turn a predicted label map into numbers and a sentence a radiologist can use.

Everything here is plain measurement on the mask: counting voxels, measuring
distances, comparing sides. No AI is involved after the segmentation itself,
so every number can be checked by hand.

A tumour can have several separate foci. Volumes are totals over all of them,
but a diameter or a side only makes sense for one focus, so those are measured
per focus; the case-level values come from the largest one.
"""

from __future__ import annotations

import numpy as np
from nibabel.affines import apply_affine, voxel_sizes
from scipy import ndimage

from src.brats.data import REGIONS, brats_labels_to_regions
from src.brats.numbers import tr_number
from src.brats.orientation import to_lps

# If at least this share of a focus lies on the smaller side, we say it
# crosses the midline. A few stray voxels should not trigger the flag.
MIDLINE_FRACTION = 0.05
# Connected pieces below this volume are counted as "specks", not listed as foci.
MIN_LESION_CM3 = 0.1
# "Measurable" enhancing disease: both diameters at least this long (the RANO size limit).
MEASURABLE_MM = 10.0

# Voxels (or pixels) that touch by a face, an edge or a corner belong together.
_TOUCH_3D = np.ones((3, 3, 3), dtype=bool)
_TOUCH_2D = np.ones((3, 3), dtype=bool)


# ---- diameters -----------------------------------------------------------------
def _longest_line(mask: np.ndarray, spacing: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The two pixel centres (mm) of a 2D mask that lie farthest apart."""
    # The farthest pair always sits on the first or last pixel of its row, so
    # those are the only candidates: exact, and small enough to compare all pairs.
    rows = np.flatnonzero(mask.any(axis=1))
    first = mask[rows].argmax(axis=1)
    last = mask.shape[1] - 1 - mask[rows, ::-1].argmax(axis=1)
    points = np.concatenate([np.stack([rows, first], axis=1), np.stack([rows, last], axis=1)]) * spacing
    squared = ((points[:, None, :] - points[None, :, :]) ** 2).sum(axis=-1)
    a, b = np.unravel_index(np.argmax(squared), squared.shape)
    return points[a], points[b]


def _longest_chord(
    mask: np.ndarray, inside: np.ndarray, spacing: np.ndarray, along: np.ndarray, across: np.ndarray
) -> tuple[float, np.ndarray]:
    """Longest line in direction ``across`` that starts and ends in ``mask`` and never leaves ``inside``.

    The slice is read along many parallel lines, four samples per pixel.
    Returns (length in mm from outer pixel edge to outer pixel edge, middle point).
    """
    step = float(spacing.min()) / 4.0
    pixels = np.argwhere(mask) * spacing
    t, s = pixels @ along, pixels @ across
    margin = float(spacing.max())
    t = np.arange(t.min(), t.max() + step, step)
    # One pixel of margin on both sides, so every line starts and ends outside the region.
    s = np.arange(s.min() - 2 * margin, s.max() + 2 * margin, step)
    points = t[:, None, None] * along + s[None, :, None] * across
    index = np.rint(points / spacing).astype(int)
    valid = ((index >= 0) & (index < mask.shape)).all(axis=-1)
    i, j = np.where(valid, index[..., 0], 0), np.where(valid, index[..., 1], 0)
    in_mask, in_inside = (mask[i, j] & valid).ravel(), (inside[i, j] & valid).ravel()

    # Every sample outside starts a new group, so samples with the same group
    # number belong to one uninterrupted stretch.
    group = np.cumsum(~in_inside)
    hits = np.flatnonzero(in_mask)
    starts = np.flatnonzero(np.diff(group[hits], prepend=-1))
    first, last = hits[starts], hits[np.append(starts[1:] - 1, len(hits) - 1)]
    # Many lines are often equally long; the middle one looks most natural when drawn.
    longest = np.flatnonzero(last - first == (last - first).max())
    best = int(longest[len(longest) // 2])
    middle = (points.reshape(-1, 2)[first[best]] + points.reshape(-1, 2)[last[best]]) / 2.0
    return float(last[best] - first[best] + 1) * step, middle


def _diameters(mask: np.ndarray, inside: np.ndarray, spacing: np.ndarray) -> dict:
    """Longest diameter of a 2D region and the longest chord perpendicular to it (mm).

    Lengths run from pixel centre to pixel centre. A region only one pixel
    thin would then be 0 mm wide, so there the pixels themselves are counted
    (two neighbouring 1 mm pixels: 2 x 1 mm).
    """
    a, b = _longest_line(mask, spacing)
    long_mm = float(np.linalg.norm(b - a))
    along = (b - a) / long_mm if long_mm > 0 else np.eye(2)[int(np.argmax(spacing))]
    across = np.array([-along[1], along[0]])
    # Size of one pixel in each direction (1 mm in every direction for 1 mm pixels).
    pixel_along, pixel_across = float(np.linalg.norm(along * spacing)), float(np.linalg.norm(across * spacing))

    # The chord is found edge to edge; taking off one pixel makes it centre to centre,
    # like the long diameter. On random ellipses both then come out about 0.5 mm short.
    edge_to_edge, short_middle = _longest_chord(mask, inside, spacing, along, across)
    short_mm = edge_to_edge - pixel_across
    if short_mm < spacing.min() / 2.0:
        long_mm, short_mm = long_mm + pixel_along, pixel_across
        if short_mm > long_mm:      # can only happen when the pixels are not square
            long_mm, short_mm, along, across = short_mm, long_mm, across, along
    short_mm = min(short_mm, long_mm)

    def line(middle: np.ndarray, direction: np.ndarray, length: float) -> list[np.ndarray]:
        return [middle - direction * length / 2.0, middle + direction * length / 2.0]

    return {"long": long_mm, "short": short_mm,
            "line_long": line((a + b) / 2.0, along, long_mm),
            "line_short": line(short_middle, across, short_mm)}


class _Grid:
    """Translates positions on the LPS working grid back to the scan as it is stored."""

    def __init__(self, affine: np.ndarray, lps_affine: np.ndarray, num_slices: int):
        self.lps_affine = lps_affine
        self.spacing = voxel_sizes(lps_affine)
        self._to_stored = np.linalg.solve(affine, lps_affine)       # LPS index -> stored index
        self.num_slices = int(num_slices)

    def voxel(self, lps_index) -> list[int]:
        return [int(v) for v in np.rint(apply_affine(self._to_stored, np.asarray(lps_index, dtype=float)))]

    def mm(self, lps_index) -> list[float]:
        return [float(v) for v in apply_affine(self.lps_affine, np.asarray(lps_index, dtype=float))]


def _measure(mask: np.ndarray, inside: np.ndarray, offset: np.ndarray, grid: _Grid) -> tuple[dict, dict]:
    """Diameters on the largest axial slice of one 3D piece, and a point inside it to jump to.

    ``mask`` is a crop of the LPS grid starting at ``offset``. ``inside`` is
    where a chord may pass (the piece itself, plus dead tissue it encloses).
    One piece can cut the slice in several islands (joined on another slice);
    the largest island is measured, never the gap between two of them.
    """
    k = int(np.argmax(mask.sum(axis=(0, 1))))
    # Holes are part of the lesion: a chord may cross them.
    allowed = ndimage.binary_fill_holes(inside[:, :, k] | mask[:, :, k])
    islands, _ = ndimage.label(allowed, structure=_TOUCH_2D)
    counts = np.bincount(islands[mask[:, :, k]])
    allowed = islands == int(np.argmax(counts))
    island = mask[:, :, k] & allowed

    found = _diameters(island, allowed, grid.spacing[:2])

    def to_mm(plane_mm: np.ndarray) -> list[float]:
        return grid.mm([*(plane_mm / grid.spacing[:2] + offset[:2]), k + offset[2]])

    # A point to jump to: the pixel nearest the centre of the island.
    pixels = np.argwhere(island)
    nearest = pixels[np.argmin(((pixels - pixels.mean(axis=0)) ** 2).sum(axis=1))]
    point = np.array([*nearest, k]) + offset
    key_voxel = grid.voxel(point)

    diameters = {
        "long": found["long"], "short": found["short"],
        # The LPS grid runs from the feet up, so this is the number the viewer shows, however the file is stored.
        "slice_index": int(point[2]), "num_slices": grid.num_slices,
        "line_long_mm": [to_mm(p) for p in found["line_long"]],
        "line_short_mm": [to_mm(p) for p in found["line_short"]],
    }
    return diameters, {"key_voxel": key_voxel, "key_mm": grid.mm(point)}


# ---- pieces, sides, slices ----------------------------------------------------------
def _pieces(mask: np.ndarray) -> list[tuple[np.ndarray, tuple[slice, ...]]]:
    """Connected pieces of a 3D mask, largest first, as (cropped mask, where the crop lies)."""
    blobs, count = ndimage.label(mask, structure=_TOUCH_3D)
    if count == 0:
        return []
    sizes = np.bincount(blobs.ravel())[1:]
    boxes = ndimage.find_objects(blobs)
    order = np.argsort(-sizes, kind="stable")
    return [(blobs[boxes[n]] == n + 1, boxes[n]) for n in order]


def _offset(box: tuple[slice, ...]) -> np.ndarray:
    return np.array([s.start for s in box])


def _enhancing_diameters(enhancing: np.ndarray, necrosis: np.ndarray, offset: np.ndarray, grid: _Grid) -> dict | None:
    """Diameters of the largest enhancing piece, or None if nothing enhances.

    Many of these tumours enhance as a ring around dead tissue. The ring is
    measured from outer edge to outer edge, so a chord may cross the necrosis.
    """
    pieces = _pieces(enhancing)
    if not pieces:
        return None
    piece, box = pieces[0]
    d, _ = _measure(piece, necrosis[box], offset + _offset(box), grid)
    return d | {
        "product_mm2": d["long"] * d["short"],
        "measurable": bool(d["long"] >= MEASURABLE_MM and d["short"] >= MEASURABLE_MM),
    }


def _side(mask: np.ndarray, first_index: int, midline: float) -> tuple[str | None, bool]:
    """(patient's side, crosses midline?) of one piece. On the LPS grid a higher index is further Left.

    The side is None when the piece lies equally on both sides.
    """
    per_index = mask.sum(axis=(1, 2))
    index = np.arange(len(per_index)) + first_index
    right, left = int(per_index[index < midline].sum()), int(per_index[index > midline].sum())
    side = None if left == right else ("left" if left > right else "right")
    return side, bool(min(left, right) >= MIDLINE_FRACTION * max(left + right, 1))


def _slice_profile(labels: np.ndarray, spacing: np.ndarray) -> dict:
    """Area (cm²) of each tissue on every axial slice, from the feet up."""
    pixel_cm2 = float(spacing[0] * spacing[1]) / 100.0

    def areas(mask: np.ndarray) -> list[float]:
        return [round(int(n) * pixel_cm2, 4) for n in mask.sum(axis=(0, 1))]

    return {
        "edema_cm2": areas(labels == 2),
        "necrosis_cm2": areas(labels == 1),
        "enhancing_cm2": areas((labels == 4) | (labels == 3)),
        "inferior_first": True,
    }


# ---- the whole case ------------------------------------------------------------------
def analyze_segmentation(
    labels: np.ndarray, affine: np.ndarray, brain_mask: np.ndarray | None = None
) -> dict:
    """Measure a BraTS label map (0, 1, 2, 4).

    Args:
        labels: (H, W, D) label map on the scan's voxel grid.
        affine: the scan's 4x4 affine (voxel index -> scanner millimetres).
        brain_mask: optional (H, W, D) bool mask of brain voxels; used only to
            locate the midline. Without it the middle of the array is used.

    Returns a dict (plain numbers and lists, ready for JSON):
        has_tumor        bool
        volumes_cm3      {"TC", "WT", "ET"}, totals over everything marked
        lesions          separate foci of at least MIN_LESION_CM3, largest first:
                         {index (1 = largest), volumes_cm3, side, crosses_midline,
                          diameters_mm, et_diameters_mm, key_voxel, key_mm}
        specks           {"count", "volume_cm3"}: pieces too small to list
        diameters_mm     {"long", "short", "slice_index", "num_slices", "line_long_mm",
                          "line_short_mm"} of the largest focus, or None. slice_index is
                         0-based and counts from the feet up, not as the file is stored.
        et_diameters_mm  the same for the largest enhancing piece, plus "product_mm2"
                         and "measurable" (both >= 10 mm), or None. Not a RANO assessment.
        side             "left" | "right" | None   (largest focus; patient's side, approximate)
        crosses_midline  bool | None               (any focus; approximate)
        bilateral        separate foci on both sides, none of them crossing the midline
        key_voxel        [i, j, k] in the stored file, inside the largest focus on its largest axial slice, or None
        key_mm           the same point in scanner millimetres, or None
        slice_profile    area per axial slice: {"edema_cm2", "necrosis_cm2", "enhancing_cm2",
                         "inferior_first"}, always from the feet up
        inferior_first   True: every slice_index here counts from the feet (absent in older results)
    """
    stored = np.asarray(labels)
    affine = np.asarray(affine, dtype=np.float64)
    # Work in one fixed layout (index 0 toward Left, 1 toward Posterior, 2 toward
    # Superior), so the result cannot depend on how the file is stored.
    labels, lps_affine = to_lps(stored, affine)
    grid = _Grid(affine, lps_affine, labels.shape[2])
    regions = brats_labels_to_regions(labels).astype(bool)
    whole = regions[1]
    voxel_cm3 = float(np.prod(grid.spacing)) / 1000.0

    def volumes(masks: np.ndarray) -> dict[str, float]:
        return {name: float(m.sum()) * voxel_cm3 for name, m in zip(REGIONS, masks)}

    result = {
        "has_tumor": bool(whole.any()), "volumes_cm3": volumes(regions),
        "lesions": [], "specks": {"count": 0, "volume_cm3": 0.0},
        "diameters_mm": None, "et_diameters_mm": None,
        "side": None, "crosses_midline": None, "bilateral": False,
        "key_voxel": None, "key_mm": None,
        "slice_profile": _slice_profile(labels, grid.spacing), "inferior_first": True,
    }
    if not result["has_tumor"]:
        return result

    midline = (labels.shape[0] - 1) / 2.0
    if brain_mask is not None and np.asarray(brain_mask).any():
        occupied = np.flatnonzero(to_lps(np.asarray(brain_mask), affine)[0].any(axis=(1, 2)))
        midline = (occupied[0] + occupied[-1]) / 2.0

    def describe(piece: np.ndarray, box: tuple[slice, ...], index: int) -> dict:
        inside_box = regions[(slice(None), *box)] & piece
        side, crosses = _side(piece, box[0].start, midline)
        diameters, key = _measure(piece, piece, _offset(box), grid)
        return {
            "index": index, "volumes_cm3": volumes(inside_box), "side": side, "crosses_midline": crosses,
            "diameters_mm": diameters,
            "et_diameters_mm": _enhancing_diameters(inside_box[2], piece & (labels[box] == 1), _offset(box), grid),
            **key,
        }

    pieces = _pieces(whole)
    # The tiny tolerance keeps exactly 0.1 cm³ from being lost to float rounding.
    listed = [p for p in pieces if p[0].sum() * voxel_cm3 >= MIN_LESION_CM3 - 1e-9]
    lesions = [describe(piece, box, n) for n, (piece, box) in enumerate(listed, start=1)]
    # With only specks there is no focus to list, but there is still a place to jump to.
    main = lesions[0] if lesions else describe(*pieces[0], 1)

    result.update({k: main[k] for k in ("diameters_mm", "side", "key_voxel", "key_mm")})
    result["lesions"] = lesions
    result["specks"] = {
        "count": len(pieces) - len(listed),
        "volume_cm3": float(sum(int(p.sum()) for p, _ in pieces[len(listed):])) * voxel_cm3,
    }
    result["crosses_midline"] = any(f["crosses_midline"] for f in lesions or [main])
    result["bilateral"] = not result["crosses_midline"] and {"left", "right"} <= {f["side"] for f in lesions}
    result["et_diameters_mm"] = _enhancing_diameters(regions[2], labels == 1, np.zeros(3, dtype=int), grid)
    return result


# ---- the sentence ------------------------------------------------------------------
def _cm3(value: float) -> str:
    """"12,3 cm³"; a real but tiny volume is not rounded down to "0,0"."""
    return "0,1 cm³'ten az" if 0 < value < 0.05 else f"{tr_number(value)} cm³"


_PLACE = {"left": "sol hemisferde", "right": "sağ hemisferde", None: "orta hatta"}


def summary_sentence(analysis: dict, source: str = "model") -> str:
    """A fixed-template Turkish summary built only from the measured numbers.

    ``source`` says who drew the mask: "model", or "corrected" for the radiologist's own version.
    """
    corrected = source == "corrected"
    if not analysis["has_tumor"]:
        return ("Radyolog düzeltmesinde işaretli tümör bölgesi yok." if corrected
                else "Model bu çalışmada tümör bölgesi işaretlemedi.")

    v, d = analysis["volumes_cm3"], analysis["diameters_mm"]
    # Analyses saved before foci were separated have no "lesions": treat them as one focus.
    count = len(analysis["lesions"]) if "lesions" in analysis else 1
    if count == 0:
        found = ("Radyolog düzeltmesinde yalnızca çok küçük parçalar var" if corrected
                 else "Model yalnızca çok küçük parçalar işaretledi")
        return (f"{found} ({analysis['specks']['count']} parça, toplam {_cm3(v['WT'])}). "
                "Bunlar ayrı bir odak sayılmaz; görüntü üzerinde kontrol edilmelidir.")

    place = _PLACE[analysis["side"]]
    if count == 1:
        parts = [f"{place[0].upper()}{place[1:]} kitle (taraf yaklaşık)."]
    else:
        parts = [f"{count} ayrı odak işaretlendi; en büyüğü {place} (taraf yaklaşık)."]
        if analysis.get("bilateral"):
            parts.append("Her iki hemisferde de odak var.")

    volumes = f"Tüm tümör (ödem dahil) {_cm3(v['WT'])}; çekirdek {_cm3(v['TC'])}"
    if v["ET"] > 0:
        parts.append(f"{volumes}, kontrast tutan {_cm3(v['ET'])}.")
    else:
        parts.append(f"{volumes}. Kontrast tutan bölge işaretlenmedi.")
    diameter = "En büyük odağın en geniş aksiyel çapı" if count > 1 else "En geniş aksiyel çap"
    parts.append(
        f"{diameter} (ödem dahil) {tr_number(d['long'], 0)} × {tr_number(d['short'], 0)} mm "
        f"(kesit {d['slice_index'] + 1}/{d['num_slices']})."
    )
    if count > 1:
        crossing = "En az bir odak orta hattı geçiyor" if analysis["crosses_midline"] else "Hiçbir odak orta hattı geçmiyor"
    else:
        crossing = "Orta hattı geçiyor" if analysis["crosses_midline"] else "Orta hattı geçmiyor"
    parts.append(f"{crossing} (yaklaşık).")
    return " ".join(parts)
