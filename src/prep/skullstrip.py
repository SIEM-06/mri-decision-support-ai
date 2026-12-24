"""Find the brain in a head MR scan: MindGrab, a very small 3D network, run with plain PyTorch.

The network is a stack of dilated 3x3x3 convolutions (MeshNet). It was trained
on many kinds of MR images by its authors, so one model serves T1, T1 with
contrast, T2 and FLAIR. Weights, licence and source: weights/README.md.

The weights are a flat list of float32 numbers in a .npy file: reading it cannot
run code, unlike a pickled checkpoint, and its checksum is verified.
"""

from __future__ import annotations

import hashlib
import io
from functools import lru_cache
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F
from scipy import ndimage

from src.prep.errors import PrepError

WEIGHTS = Path(__file__).with_name("weights") / "mindgrab.npy"
WEIGHTS_SHA256 = "c9a01490fe2d13acc1515fd019b69db176ebe6f40c9b84aeb77f25acbc2ee0f3"          # of the numbers themselves; equals the checksum published by the authors

CHANNELS = 15
DILATIONS = (16, 8, 4, 2, 1) * 5
SIDE = 256                         # the network was trained on 256^3 voxels of 1 mm ...
# ... stored with index 0 toward Left, 1 toward Inferior, 2 toward Anterior (LPS vectors, one per column).
_DIRECTION = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, -1.0, 0.0]])

# An adult brain with the fluid around it is about 1000-1800 cm3. Outside these
# wide limits (children, missing parts of the head) the mask is not believed.
PLAUSIBLE_CM3 = (600.0, 2300.0)


@lru_cache(maxsize=1)
def _network() -> tuple[list[torch.Tensor], torch.Tensor, float]:
    """(kernels of the 25 layers, weights of the brain-versus-rest decision, its offset)."""
    numbers = np.load(io.BytesIO(WEIGHTS.read_bytes()), allow_pickle=False)
    if numbers.dtype != np.dtype("<f4") or hashlib.sha256(numbers.tobytes()).hexdigest() != WEIGHTS_SHA256:
        raise PrepError("weights", "Beyin ayırma modelinin dosyası bozuk; programı yeniden kur.")
    kernels, start = [], 0
    for layer in range(len(DILATIONS)):
        inputs = CHANNELS if layer else 1
        size = 27 * inputs * CHANNELS
        kernel = numbers[start:start + size].reshape(3, 3, 3, inputs, CHANNELS)      # x, y, z, in, out
        kernels.append(torch.from_numpy(kernel.transpose(4, 3, 0, 1, 2).copy()))
        start += size
    decision = numbers[start:start + 2 * CHANNELS].reshape(CHANNELS, 2)              # columns: rest, brain
    offset = numbers[start + 2 * CHANNELS:]
    return kernels, torch.from_numpy(decision[:, 1] - decision[:, 0]), float(offset[1] - offset[0])


@torch.inference_mode()
def _run(volume: np.ndarray) -> np.ndarray:
    """Score per voxel; above 0 is brain."""
    kernels, decision, offset = _network()
    x = torch.from_numpy(volume)[None, None]
    for kernel, dilation in zip(kernels, DILATIONS):
        x = F.conv3d(x, kernel, padding=dilation, dilation=dilation)
        variance, mean = torch.var_mean(x, dim=(2, 3, 4), keepdim=True, correction=0)
        x -= mean
        x *= (variance + 1e-5).rsqrt()
        x = F.gelu(x, approximate="tanh")
    return (torch.tensordot(x[0], decision, dims=([0], [0])) + offset).numpy()


def _to_range(voxels: np.ndarray) -> np.ndarray:
    """Scale to 0..255 so that the brightest 2% of the non-zero voxels (fat, vessels) are cut off."""
    voxels = voxels.astype(np.float32)
    low = float(voxels.min())
    if low < 0 and (voxels < 0).mean() < 0.02:
        low = 0.0
    inside = np.sort(voxels, axis=None)
    high = float(inside[-1 - int(0.02 * np.count_nonzero(voxels))])
    if high <= low:
        raise PrepError("flat_image", "Görüntü neredeyse tek renk; beyin bulunamadı.")
    return np.clip((voxels - low) * (255.0 / (high - low)), 0, 255)


def _network_input(image: sitk.Image) -> tuple[sitk.Image, np.ndarray]:
    """(the 256^3 image, its voxels in network order scaled to 0..1)."""
    scaled = sitk.GetImageFromArray(_to_range(sitk.GetArrayViewFromImage(image)))
    scaled.CopyInformation(image)
    centre = np.array(image.TransformContinuousIndexToPhysicalPoint([(n - 1) / 2 for n in image.GetSize()]))
    origin = centre - _DIRECTION @ np.full(3, (SIDE - 1) / 2)
    cube = sitk.Resample(scaled, [SIDE] * 3, sitk.Transform(), sitk.sitkLinear, origin.tolist(), [1.0] * 3,
                         _DIRECTION.ravel().tolist(), 0.0)
    voxels = np.rint(sitk.GetArrayFromImage(cube)).transpose(2, 1, 0)

    low, high = np.quantile(voxels, [0.02, 0.98])
    if high <= low:
        low, high = np.quantile(voxels[voxels > 0], [0.02, 0.98])
    return cube, np.clip((voxels - low) / (high - low + 1e-3), 0, 1).astype(np.float32)


def _head_box(volume: np.ndarray) -> tuple[slice, ...]:
    """The part that holds the head, plus a margin: air costs time and changes nothing.

    On two patients the mask was as good as with the whole cube, in 60% of the time.
    """
    head = ndimage.binary_opening(volume > 0.05, iterations=2)
    if not head.any():
        return (slice(None),) * 3
    return tuple(slice(max(s.start - 8, 0), s.stop + 8) for s in ndimage.find_objects(head.astype(np.uint8))[0])


def find_brain(image: sitk.Image) -> sitk.Image:
    """The brain in ``image``, a 3D head scan with the skull on, as a 1 mm float image (1 inside, 0 outside).

    It has its own grid, finer than most scans, so that it can be put on any
    other grid without the stair steps of thick slices: see :func:`on_grid`.
    Raises PrepError when no plausible brain is found.
    """
    cube, volume = _network_input(image)
    box = _head_box(volume)
    found = np.zeros(volume.shape, dtype=bool)
    found[box] = _run(volume[box].copy()) > 0
    blobs, count = ndimage.label(found)
    if count == 0:
        raise PrepError("no_brain", "Görüntüde beyin bulunamadı. Bu bir kafa MR'ı mı?")
    found = ndimage.binary_fill_holes(blobs == int(np.argmax(np.bincount(blobs.ravel())[1:])) + 1)
    volume_cm3 = float(np.count_nonzero(found)) / 1000.0
    if not PLAUSIBLE_CM3[0] <= volume_cm3 <= PLAUSIBLE_CM3[1]:
        raise PrepError("brain_volume", f"Bulunan beyin hacmi olağandışı ({volume_cm3:.0f} cm³); beyin ayrılamadı.")
    soft = sitk.GetImageFromArray(found.transpose(2, 1, 0).astype(np.float32))
    soft.CopyInformation(cube)
    return soft


def on_grid(brain: sitk.Image, grid: sitk.Image) -> sitk.Image:
    """The brain as a mask (uint8, 0/1) on the voxels of ``grid``."""
    return sitk.Resample(brain, grid, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32) > 0.5
