"""Rigid alignment of two scans of the same head, with a check that it worked.

Rigid means: only turned and shifted, never stretched, so volumes stay true.
The match is judged by mutual information, which asks "does knowing one image
help to predict the other?" and therefore works between different sequences.

The optimiser always returns *something*. Whether that is an alignment is
decided afterwards by two measured things:

* ``quality``: how well edges of the two images run along each other inside the
  brain (0 = unrelated, 1 = identical). Different heads, or the same head left
  crooked, score low because their folds do not coincide.
* ``sharpness``: how much of that is lost when the scan is pushed 6 mm away. Two
  different heads fit equally badly everywhere, so they lose almost nothing.
* ``spread_mm``: the search is started from different positions; a trustworthy
  answer does not depend on the start.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import SimpleITK as sitk
from scipy import ndimage

from src.prep.errors import PrepError

WORK_SPACING_MM = 2.0
# Set from right and wrong pairs of real scans; the measured numbers are in docs/HAZIRLIK_HATTI.md.
MIN_QUALITY = 0.25
MIN_SHARPNESS = 0.12
MAX_SPREAD_MM = 2.0
_SAMPLING_SEED = 1234


@dataclass(frozen=True)
class Registration:
    """``transform`` maps points of the fixed scan to the moving one, as ``sitk.Resample`` expects."""

    transform: sitk.Euler3DTransform
    ok: bool
    quality: float
    sharpness: float
    spread_mm: float
    rotation_deg: float
    shift_mm: float                      # how far the centre of the fixed brain (or image) moves
    reason: str | None = None            # Turkish, when not ok


def _coarse(image: sitk.Image, spacing: float) -> sitk.Image:
    """Smooth and resample to ``spacing`` mm isotropic, whatever the slice thickness."""
    image = sitk.Cast(image, sitk.sitkFloat32)
    old = np.array(image.GetSpacing())
    sigma = [max(spacing * 0.5 if s < spacing else 0.01, 0.01) for s in old]
    smooth = sitk.SmoothingRecursiveGaussian(image, sigma) if min(image.GetSize()) >= 4 else image
    size = np.maximum(np.ceil(np.array(image.GetSize()) * old / spacing), 1).astype(int)
    first = image.TransformContinuousIndexToPhysicalPoint(((spacing / old - 1) / 2).tolist())
    return sitk.Resample(smooth, size.tolist(), sitk.Transform(), sitk.sitkLinear, first, [spacing] * 3,
                         image.GetDirection(), 0.0)


def _clip_bright(image: sitk.Image) -> sitk.Image:
    """Cut off the brightest 1% so that fat and vessels do not take up the whole histogram."""
    values = sitk.GetArrayViewFromImage(image)
    low, high = np.percentile(values[values != 0] if (values != 0).any() else values, [1, 99])
    return sitk.Clamp(image, sitk.sitkFloat32, float(min(low, 0)), float(high))


def _centre_of_mass(image: sitk.Image) -> np.ndarray:
    values = np.clip(sitk.GetArrayViewFromImage(image), 0, None)
    head = values > values.mean()
    index = np.argwhere(head).mean(axis=0) if head.any() else (np.array(head.shape) - 1) / 2
    return np.array(image.TransformContinuousIndexToPhysicalPoint(index[::-1].tolist()))


def _optimise(fixed: sitk.Image, moving: sitk.Image, mask: sitk.Image | None, start: sitk.Transform,
              levels: tuple[int, ...]) -> tuple[sitk.Euler3DTransform, float]:
    method = sitk.ImageRegistrationMethod()
    method.SetMetricAsMattesMutualInformation(32)
    if mask is not None:
        method.SetMetricFixedMask(mask)
    method.SetMetricSamplingStrategy(method.RANDOM)
    method.SetMetricSamplingPercentage(0.25, _SAMPLING_SEED)
    method.SetInterpolator(sitk.sitkLinear)
    method.SetOptimizerAsRegularStepGradientDescent(learningRate=2.0, minStep=0.002, numberOfIterations=200,
                                                    relaxationFactor=0.6, gradientMagnitudeTolerance=1e-6)
    method.SetOptimizerScalesFromPhysicalShift()
    method.SetShrinkFactorsPerLevel(list(levels))
    method.SetSmoothingSigmasPerLevel([level / 2 if level > 1 else 0 for level in levels])
    method.SmoothingSigmasAreSpecifiedInPhysicalUnitsOff()
    transform = sitk.Euler3DTransform(start)
    method.SetInitialTransform(transform, inPlace=True)
    method.Execute(fixed, moving)
    return transform, float(method.GetMetricValue())


def _shift_between(a: sitk.Transform, b: sitk.Transform, points: np.ndarray) -> float:
    """Largest distance (mm) between where two transforms send the same points."""
    return max(float(np.linalg.norm(np.subtract(a.TransformPoint(p), b.TransformPoint(p)))) for p in points.tolist())


def edge_agreement(fixed: np.ndarray, moving: np.ndarray, inside: np.ndarray) -> float:
    """How parallel the edges of two images run, averaged over the clear edges of ``fixed`` (0..1).

    Direction only: whether tissue is brighter or darker does not matter, so
    T1 and T2 can be compared. Unrelated images give 1/3 (random directions),
    which is mapped to 0.
    """
    a = np.stack(np.gradient(ndimage.gaussian_filter(fixed.astype(np.float32), 0.5)))
    b = np.stack(np.gradient(ndimage.gaussian_filter(moving.astype(np.float32), 0.5)))
    size_a, size_b = np.sqrt((a ** 2).sum(axis=0)), np.sqrt((b ** 2).sum(axis=0))
    if inside.sum() < 100:
        return 0.0
    clear = inside & (size_a > np.percentile(size_a[inside], 40)) & (size_b > np.percentile(size_b[inside], 30))
    if clear.sum() < 100:
        return 0.0
    cosine = (a * b).sum(axis=0)[clear] / (size_a[clear] * size_b[clear])
    return float(np.clip((np.mean(cosine ** 2) - 1 / 3) / (2 / 3), 0.0, 1.0))


def register(fixed: sitk.Image, moving: sitk.Image, mask: sitk.Image | None = None) -> Registration:
    """Find how ``moving`` must be turned and shifted to lie on ``fixed``.

    ``mask`` (uint8 on the grid of ``fixed``): where the brain is. Strongly
    advised: jaw, neck and scalp move independently of the brain.
    """
    small_fixed, small_moving = _coarse(fixed, WORK_SPACING_MM), _coarse(moving, WORK_SPACING_MM)
    if min(small_fixed.GetSize()) < 16 or min(small_moving.GetSize()) < 16:
        raise PrepError("too_small", "Seri hizalama için çok küçük bir bölgeyi kaplıyor.")
    f, m = _clip_bright(small_fixed), _clip_bright(small_moving)
    if mask is not None:
        small_mask = sitk.Resample(mask, small_fixed, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
        wide_mask = sitk.BinaryDilate(small_mask, [2, 2, 2])
        inside = sitk.GetArrayFromImage(small_mask) > 0
        index = np.argwhere(inside)
    else:
        wide_mask = None
        values = sitk.GetArrayViewFromImage(small_fixed)
        inside = np.array(values > values.mean())
        index = np.argwhere(inside)
    if len(index) < 1000:
        raise PrepError("too_small", "Seri hizalama için çok küçük bir bölgeyi kaplıyor.")
    low, high = index.min(axis=0), index.max(axis=0)
    corners = np.array([small_fixed.TransformIndexToPhysicalPoint([int((low, high)[c >> axis & 1][axis]) for axis in (2, 1, 0)])
                        for c in range(8)])
    centre = corners.mean(axis=0)

    # Start 1: the positions written in the files (same visit: nearly right). Start 2: head on head.
    header = sitk.Euler3DTransform(centre.tolist(), 0.0, 0.0, 0.0)
    shifted = sitk.Euler3DTransform(header)
    shifted.SetTranslation((_centre_of_mass(m) - _centre_of_mass(f)).tolist())
    judge = _Judge(small_fixed, small_moving, inside, corners, centre)
    result = _search(f, m, wide_mask, [header, shifted], (4, 2, 1), judge)
    if not result.ok:
        # Rare: the head was turned by 20 degrees or more. Try many turned starts coarsely, keep the best three.
        tries = []
        for nod in (-25.0, 0.0, 25.0):
            for turn in (-25.0, 0.0, 25.0):
                start = sitk.Euler3DTransform(shifted)
                start.SetRotation(float(np.radians(nod)), 0.0, float(np.radians(turn)))
                try:
                    tries.append(_optimise(f, m, wide_mask, start, (4,)))
                except RuntimeError:
                    continue
        tries.sort(key=lambda run: run[1])
        if tries:
            second = _search(f, m, wide_mask, [t for t, _ in tries[:3]], (2, 1), judge)
            result = second if second.ok or second.quality > result.quality else result
    return result


@dataclass(frozen=True)
class _Judge:
    """Turns a found transform into a :class:`Registration` with its measured quality."""

    fixed: sitk.Image
    moving: sitk.Image
    inside: np.ndarray
    corners: np.ndarray
    centre: np.ndarray

    def __call__(self, best: sitk.Euler3DTransform, spread: float) -> Registration:
        # The outline of any two heads can be made to match, so only the inside is judged.
        deep = ndimage.binary_erosion(self.inside, iterations=2)
        pushed = sitk.Euler3DTransform(best)
        pushed.SetParameters(np.add(best.GetParameters(), [0, 0, 0, 4.0, 4.0, 0]).tolist())
        still = sitk.GetArrayFromImage(self.fixed)
        quality, elsewhere = (edge_agreement(still, sitk.GetArrayFromImage(
            sitk.Resample(self.moving, self.fixed, t, sitk.sitkLinear, 0.0)), deep) for t in (best, pushed))
        sharpness = quality - elsewhere
        reason = None
        if quality < MIN_QUALITY or sharpness < MIN_SHARPNESS:
            reason = ("Görüntülerin kenarları üst üste gelmiyor (başka bir hasta, başka bir bölge ya da "
                      "çok bozuk görüntü olabilir).")
        elif spread > MAX_SPREAD_MM:
            reason = "Hizalama başlangıç konumuna göre değişiyor; sonuç güvenilir değil."
        shift = float(np.linalg.norm(np.subtract(best.TransformPoint(self.centre.tolist()), self.centre)))
        return Registration(best, reason is None, quality, sharpness, spread, rotation_degrees(best), shift, reason)


def _search(f: sitk.Image, m: sitk.Image, mask: sitk.Image | None, starts: list[sitk.Euler3DTransform],
            levels: tuple[int, ...], judge: _Judge) -> Registration:
    """Optimise from every start, take the best match and check that another start agrees with it."""
    runs = []
    for start in starts:
        try:
            runs.append(_optimise(f, m, mask, start, levels))
        except RuntimeError:                       # this start does not overlap at all
            continue
    if not runs:
        return Registration(starts[0], False, 0.0, 0.0, float("inf"), 0.0, 0.0, "Seriler hiç örtüşmüyor.")
    runs.sort(key=lambda run: run[1])
    best = runs[0][0]
    # One start failing outright is normal (a header may be far off); then a restart
    # from a nudged position must come back to the best answer.
    nudged = sitk.Euler3DTransform(best)
    nudged.SetParameters(np.add(best.GetParameters(), [0.07, -0.07, 0.07, 5.0, -5.0, 5.0]).tolist())
    others = [transform for transform, _ in runs[1:]]
    try:
        others.append(_optimise(f, m, mask, nudged, (2, 1))[0])
    except RuntimeError:
        pass
    spread = min((_shift_between(best, other, judge.corners) for other in others), default=float("inf"))
    return judge(best, spread)


def rotation_degrees(transform: sitk.Euler3DTransform) -> float:
    """Total turning angle."""
    matrix = np.array(transform.GetMatrix()).reshape(3, 3)
    return float(np.degrees(np.arccos(np.clip((np.trace(matrix) - 1) / 2, -1.0, 1.0))))
