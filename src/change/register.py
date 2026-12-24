"""Lay an earlier scan of the same head over a later one (rigid registration).

A head does not change shape between two visits, only its position in the scanner does. So six
numbers describe the step: three rotations and three shifts. They are found by turning and moving the earlier scan
until its grey values "explain" those of the later one best (mutual information). That
works even when the two scans have different brightness or contrast.

Everything is done in scanner millimetres, so different grids and voxel sizes need no special care.

A registration always returns *some* transform, also for two different people. ``quality`` is the
guard against that: see :func:`edge_agreement`.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import SimpleITK as sitk
from nibabel.affines import apply_affine, voxel_sizes
from scipy import ndimage

SEED = 20
BRAIN_RADIUS_MM = 60.0
QUALITY_MM = 2.0
# RAS (NIfTI) and LPS (ITK) millimetres differ in the sign of the first two axes.
RAS_LPS = np.diag([-1.0, -1.0, 1.0, 1.0])


@dataclass(frozen=True)
class Volume:
    """One scan on its own grid. ``affine`` is NIfTI's: voxel index -> scanner mm (RAS)."""

    image: np.ndarray        # float32
    brain: np.ndarray        # bool: where to look
    tumour: np.ndarray       # bool: ignored, because it is what changes
    affine: np.ndarray


@dataclass(frozen=True)
class Registration:
    matrix: np.ndarray       # 4x4, later scanner mm (RAS) -> earlier scanner mm (RAS)
    quality: float           # 0..1, see edge_agreement
    rotation_deg: float
    shift_mm: float          # how far the middle of the brain moved


# ---- numpy <-> SimpleITK ----------------------------------------------------------------
def to_sitk(data: np.ndarray, affine: np.ndarray) -> sitk.Image:
    image = sitk.GetImageFromArray(np.ascontiguousarray(data.transpose(2, 1, 0)))
    lps = RAS_LPS @ affine
    spacing = voxel_sizes(affine)
    image.SetSpacing([float(s) for s in spacing])
    # Header numbers are often single precision; ITK insists on perpendicular axes, so take the nearest exact rotation.
    u, _, vt = np.linalg.svd(lps[:3, :3] / spacing)
    image.SetDirection((u @ vt).ravel().tolist())
    image.SetOrigin(lps[:3, 3].tolist())
    return image


def to_numpy(image: sitk.Image) -> np.ndarray:
    return sitk.GetArrayFromImage(image).transpose(2, 1, 0)


def _to_transform(matrix: np.ndarray) -> sitk.AffineTransform:
    lps = RAS_LPS @ matrix @ RAS_LPS
    transform = sitk.AffineTransform(3)
    transform.SetMatrix(lps[:3, :3].ravel().tolist())
    transform.SetTranslation(lps[:3, 3].tolist())
    return transform


def _to_matrix(transform: sitk.Euler3DTransform) -> np.ndarray:
    rotation = np.array(transform.GetMatrix()).reshape(3, 3)
    centre, shift = np.array(transform.GetCenter()), np.array(transform.GetTranslation())
    lps = np.eye(4)
    lps[:3, :3] = rotation
    lps[:3, 3] = shift + centre - rotation @ centre
    return RAS_LPS @ lps @ RAS_LPS


def resample(
    data: np.ndarray, affine: np.ndarray, matrix: np.ndarray, shape: tuple[int, ...], target_affine: np.ndarray
) -> np.ndarray:
    """``data`` as float32 on another grid, linearly interpolated; 0 where it has no voxels."""
    grid = to_sitk(np.zeros(shape, dtype=np.uint8), target_affine)
    moved = sitk.Resample(to_sitk(data.astype(np.float32), affine), grid, _to_transform(matrix),
                          sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    return to_numpy(moved)


# ---- the search ---------------------------------------------------------------------------
def _grey(volume: Volume) -> np.ndarray:
    """Grey values between the 0.5th and 99.5th percentile of the brain, as 0..1 (0 outside)."""
    low, high = np.percentile(volume.image[volume.brain], [0.5, 99.5])
    scaled = np.clip((volume.image - low) / max(float(high - low), 1e-6), 0.0, 1.0)
    return np.where(volume.brain, scaled, 0.0).astype(np.float32)


def _grid_around(brain: np.ndarray, affine: np.ndarray, mm: float, margin_mm: float) -> sitk.Image:
    """An empty grid with ``mm`` voxels along the scan's own axes that holds the brain plus a margin."""
    spacing = voxel_sizes(affine)
    box = ndimage.find_objects(brain.astype(np.uint8))[0]
    low = np.array([s.start for s in box]) - 0.5 - margin_mm / spacing
    size_mm = (np.array([s.stop for s in box]) - 0.5 + margin_mm / spacing - low) * spacing
    size = np.maximum(1, np.ceil(size_mm / mm)).astype(int)
    grid_affine = affine.copy()
    grid_affine[:3, :3] *= mm / spacing
    grid_affine[:3, 3] = apply_affine(affine, low + 0.5 * mm / spacing)
    return to_sitk(np.zeros(tuple(size), dtype=np.uint8), grid_affine)


class _Pair:
    """Both scans at one resolution, ready for the metric."""

    def __init__(self, later: Volume, earlier: Volume, mm: float):
        def prepare(volume: Volume, margin_mm: float) -> tuple[sitk.Image, sitk.Image, sitk.Image]:
            def move(data: np.ndarray, interpolator: int) -> sitk.Image:
                return sitk.Resample(data, grid, sitk.Transform(), interpolator, 0.0)

            grid = _grid_around(volume.brain, volume.affine, mm, margin_mm)
            grey = sitk.SmoothingRecursiveGaussian(to_sitk(_grey(volume), volume.affine), [max(0.5, mm / 2.0)] * 3)
            brain, tumour = (to_sitk(m.astype(np.uint8), volume.affine) for m in (volume.brain, volume.tumour))
            return move(grey, sitk.sitkLinear), move(brain, sitk.sitkNearestNeighbor), move(tumour, sitk.sitkNearestNeighbor)

        self.mm = mm
        self.fixed, brain, tumour = prepare(later, 0.0)
        # The tumour of both dates is left out: a large one that is gone (or new) otherwise pulls the brains apart
        # (seen in a real patient with a 60 mm cyst).
        self.fixed_mask = brain & (tumour == 0)
        # The earlier scan is not limited to its brain, and has empty space around it: otherwise the search can
        # gain by pushing the parts that do not fit out of the picture (seen with a scan that was cut off).
        # The fine levels start close to the answer and need less space.
        self.moving, _, tumour = prepare(earlier, min(60.0, 15.0 * mm))
        self.moving_mask = tumour == 0

    def method(self, share: float) -> sitk.ImageRegistrationMethod:
        r = sitk.ImageRegistrationMethod()
        r.SetMetricAsMattesMutualInformation(32)
        r.SetInterpolator(sitk.sitkLinear)
        r.SetMetricFixedMask(self.fixed_mask)
        r.SetMetricMovingMask(self.moving_mask)
        if share < 1.0:
            r.SetMetricSamplingStrategy(r.REGULAR)
            r.SetMetricSamplingPercentage(share, SEED)
        return r

    def score(self, transform: sitk.Transform) -> float:
        method = self.method(1.0)
        method.SetInitialTransform(transform)
        try:
            return method.MetricEvaluate(self.fixed, self.moving)
        except RuntimeError:            # no overlap at all
            return np.inf

    def refine(self, transform: sitk.Euler3DTransform, share: float, iterations: int) -> sitk.Euler3DTransform:
        method = self.method(share)
        result = sitk.Euler3DTransform(transform)
        method.SetInitialTransform(result, inPlace=True)
        method.SetOptimizerAsRegularStepGradientDescent(
            learningRate=self.mm, minStep=0.001, numberOfIterations=iterations, relaxationFactor=0.7,
            gradientMagnitudeTolerance=1e-8)
        # A turn of 1/60 rad moves the outside of the brain by about 1 mm, as much as a shift of 1 mm.
        # (Fixed here because ITK's own estimate of these weights draws random points.)
        method.SetOptimizerScales([BRAIN_RADIUS_MM**2] * 3 + [1.0] * 3)
        try:
            method.Execute(self.fixed, self.moving)
        except RuntimeError:
            return transform
        return result


@contextmanager
def _one_thread():
    """Several threads add up the score in a varying order; in one real patient that moved the result by 0.001 mm
    from run to run. One thread gives the same bytes every time and costs a third more time.

    ITK only offers this as a setting for the whole program, so it is put back afterwards.
    """
    before = sitk.ProcessObject.GetGlobalDefaultNumberOfThreads()
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    try:
        yield
    finally:
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(before)


def _centre(mask: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """Middle of a mask in LPS mm."""
    return (RAS_LPS @ affine @ np.append(ndimage.center_of_mass(mask), 1.0))[:3]


def _starts(later: Volume, earlier: Volume) -> list[sitk.Euler3DTransform]:
    """First guesses: trust the headers, or put the brains on top of each other, straight or turned by 20°."""
    centre = _centre(later.brain, later.affine)
    shift = _centre(earlier.brain, earlier.affine) - centre
    turn = np.deg2rad(20.0)
    turns = [(0.0, 0.0, 0.0)] + [tuple(sign * turn * (axis == a) for a in range(3)) for axis in range(3) for sign in (-1, 1)]
    guesses = [((0.0, 0.0, 0.0), np.zeros(3))] + [(angles, shift) for angles in turns]
    return [sitk.Euler3DTransform(centre.tolist(), *angles, move.tolist()) for angles, move in guesses]


def edge_agreement(later: Volume, earlier: Volume, matrix: np.ndarray) -> float:
    """How well the edges inside the two brains run along each other: 1 = everywhere parallel, 0 = as in unrelated scans.

    Looks at the direction of the clearest edges of the later scan (folds, ventricles), not at brightness, so it
    also works when the contrast differs. The outline of the brain is left out (two different people have
    similar outlines), and so is the tumour of both dates.
    """
    sizes = voxel_sizes(later.affine)
    shape = tuple(max(1, int(round(n * s / QUALITY_MM))) for n, s in zip(later.image.shape, sizes))
    grid = later.affine.copy()
    grid[:3, :3] *= QUALITY_MM / sizes
    here = np.eye(4)

    def on_grid(volume: Volume, to: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        def move(data: np.ndarray) -> np.ndarray:
            return resample(data, volume.affine, to, shape, grid)

        smooth = ndimage.gaussian_filter(_grey(volume), 1.6 / voxel_sizes(volume.affine))
        return np.stack(np.gradient(move(smooth))), move(volume.brain) > 0.5, move(volume.tumour) > 0.1

    a, brain_a, tumour_a = on_grid(later, here)
    b, brain_b, tumour_b = on_grid(earlier, matrix)
    inside = ndimage.binary_erosion(brain_a & brain_b, iterations=2) & ~tumour_a & ~tumour_b
    if inside.sum() < 5_000:                       # 40 cm³ in common is too little to judge
        return 0.0
    size_a, size_b = np.linalg.norm(a, axis=0), np.linalg.norm(b, axis=0)
    clear = inside & (size_a > np.percentile(size_a[inside], 60.0))
    cosine = (a * b).sum(axis=0)[clear] / np.maximum(size_a[clear] * size_b[clear], 1e-9)
    # Two random directions in space have a mean squared cosine of 1/3.
    return float(np.clip((np.mean(cosine**2) - 1 / 3) * 1.5, 0.0, 1.0))


@_one_thread()
def register(later: Volume, earlier: Volume) -> Registration:
    """Find where every point of ``later`` lies in ``earlier``."""
    coarse, middle = _Pair(later, earlier, 8.0), _Pair(later, earlier, 4.0)
    # Several first guesses are improved a little; the best two compete at the next level, the winner goes on.
    tried = [coarse.refine(t, 1.0, 60) for t in sorted(_starts(later, earlier), key=coarse.score)[:4]]
    tried = [middle.refine(t, 1.0, 60) for t in sorted(tried, key=coarse.score)[:2]]
    best = min(tried, key=middle.score)
    for mm, share in ((2.0, 0.25), (1.0, 0.1)):
        best = _Pair(later, earlier, mm).refine(best, share, 60)

    matrix = _to_matrix(best)
    centre = RAS_LPS @ np.append(_centre(later.brain, later.affine), 1.0)
    cosine = (np.trace(matrix[:3, :3]) - 1.0) / 2.0
    return Registration(
        matrix=matrix, quality=edge_agreement(later, earlier, matrix),
        rotation_deg=float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))),
        shift_mm=float(np.linalg.norm((matrix @ centre - centre)[:3])),
    )
