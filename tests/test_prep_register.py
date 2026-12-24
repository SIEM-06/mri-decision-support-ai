"""Alignment: known movements must be found, unrelated images must be refused."""

import numpy as np
import pytest
import SimpleITK as sitk
from scipy import ndimage

from src.prep.pipeline import to_sitk
from src.prep.register import register, rotation_degrees


def head(seed, size=96, contrast=1):
    """A blob-like "brain" with random inner structure; ``contrast`` 2 shows the same tissue in other colours."""
    rng = np.random.default_rng(seed)
    grid = np.stack(np.meshgrid(*[np.linspace(-1, 1, size)] * 3, indexing="ij"))
    inside = (grid[0] / 0.65) ** 2 + (grid[1] / 0.8) ** 2 + (grid[2] / 0.6) ** 2 < 1
    tissue = np.digitize(ndimage.gaussian_filter(rng.normal(size=(size,) * 3), 4), np.array([-0.4, 0, 0.4]) * 0.02)
    table = np.array([[400, 900, 700, 200], [900, 300, 500, 1000]])[contrast - 1]
    image = np.where(inside, table[tissue], 0) + rng.normal(0, 15, inside.shape)
    return image.astype(np.float32), inside


def place(data, spacing=2.0):
    affine = np.diag([spacing, spacing, spacing, 1.0])
    affine[:3, 3] = -spacing * (np.array(data.shape) - 1) / 2
    return to_sitk(data, affine)


@pytest.mark.parametrize("angles, shift", [((0, 0, 0), (0, 0, 0)), ((6, -4, 8), (7, -5, 4)), ((0, 0, -12), (25, 10, -30)),
                                           ((26, 0, 0), (0, 20, 0))])
def test_known_movement_is_found_across_contrasts(angles, shift):
    a, inside = head(1)
    b, _ = head(1, contrast=2)
    fixed, still, mask = place(a), place(b), place(inside.astype(np.uint8))
    truth = sitk.Euler3DTransform((0, 0, 0), *np.deg2rad(angles), shift)
    # moving(truth(p)) = still(p)
    moving = sitk.Resample(still, still, truth.GetInverse(), sitk.sitkLinear, 0.0)
    result = register(fixed, moving, mask)
    points = [(x, y, z) for x in (-50, 50) for y in (-60, 60) for z in (-50, 50)]
    error = max(np.linalg.norm(np.subtract(result.transform.TransformPoint(p), truth.TransformPoint(p))) for p in points)
    assert result.ok and error < 0.7
    assert result.rotation_deg == pytest.approx(rotation_degrees(truth), abs=0.7)


def test_another_head_is_refused():
    a, inside = head(1)
    b, _ = head(2, contrast=2)
    result = register(place(a), place(b), place(inside.astype(np.uint8)))
    assert not result.ok and result.reason


def test_same_result_every_time():
    a, inside = head(3, size=64)
    b, _ = head(3, size=64, contrast=2)
    runs = [register(place(a, 3.0), place(b, 3.0), place(inside.astype(np.uint8), 3.0)) for _ in range(2)]
    np.testing.assert_allclose(runs[0].transform.GetParameters(), runs[1].transform.GetParameters(), atol=1e-6)
