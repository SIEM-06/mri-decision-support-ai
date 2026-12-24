"""Rigid alignment of two scans of the same head, with a check that it worked.

Rigid means: only turned and shifted, never stretched, so volumes stay true.
The match is judged by mutual information, which asks "does knowing one image
help to predict the other?" and therefore works between different sequences.

The optimiser always returns *something*. Whether that is an alignment is
decided afterwards by two measured things:

* ``quality``: how well edges of the two images run along each other inside the
  brain (0 = unrelated, 1 = identical). Different heads, or the same head left
  crooked, score low because their folds do not coincide.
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
MIN_QUALITY = 0.35
MAX_SPREAD_MM = 2.0
_SAMPLING_SEED = 1234


@dataclass(frozen=True)
class Registration:
    """``transform`` maps points of the fixed scan to the moving one, as ``sitk.Resample`` expects."""

    transform: sitk.Euler3DTransform
    ok: bool
    quality: float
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
    a = np.stack(np.gradient(ndimage.gaussian_filter(fixed.astype(np.float32), 1.0)))
    b = np.stack(np.gradient(ndimage.gaussian_filter(moving.astype(np.float32), 1.0)))
    size_a, size_b = np.sqrt((a ** 2).sum(axis=0)), np.sqrt((b ** 2).sum(axis=0))
    if inside.sum() < 100:
        return 0.0
    clear = inside & (size_a > np.percentile(size_a[inside], 60)) & (size_b > np.percentile(size_b[inside], 30))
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
    runs = []
    for start in (header, shifted):
        try:
            runs.append(_optimise(f, m, wide_mask, start, (4, 2, 1)))
        except RuntimeError:                       # the start does not overlap at all
            continue
    if not runs:
        return Registration(header, False, 0.0, float("inf"), 0.0, 0.0, "Seriler hiç örtüşmüyor.")
    runs.sort(key=lambda run: run[1])
    best = runs[0][0]
    # How far the answers of the different starts lie apart. One start failing outright is
    # normal (a header may be far off); then a restart near the best answer must return to it.
    nudged = sitk.Euler3DTransform(best)
    nudged.SetParameters(np.add(best.GetParameters(), [0.07, -0.07, 0.07, 5.0, -5.0, 5.0]).tolist())
    again = _optimise(f, m, wide_mask, nudged, (2, 1))[0]
    spread = min([_shift_between(best, again, corners)] + [_shift_between(best, r[0], corners) for r in runs[1:]])

    moved = sitk.GetArrayFromImage(sitk.Resample(small_moving, small_fixed, best, sitk.sitkLinear, 0.0))
    quality = edge_agreement(sitk.GetArrayFromImage(small_fixed), moved, inside)
    reason = None
    if quality < MIN_QUALITY:
        reason = "Görüntülerin kenarları üst üste gelmiyor (başka bir hasta, başka bir bölge ya da çok bozuk görüntü olabilir)."
    elif spread > MAX_SPREAD_MM:
        reason = "Hizalama başlangıç konumuna göre değişiyor; sonuç güvenilir değil."
    return Registration(best, reason is None, quality, spread, rotation_degrees(best),
                        float(np.linalg.norm(np.subtract(best.TransformPoint(centre.tolist()), centre))), reason)


def rotation_degrees(transform: sitk.Euler3DTransform) -> float:
    """Total turning angle."""
    matrix = np.array(transform.GetMatrix()).reshape(3, 3)
    return float(np.degrees(np.arccos(np.clip((np.trace(matrix) - 1) / 2, -1.0, 1.0))))
