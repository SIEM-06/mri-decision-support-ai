"""The 3D SegResNet model, checkpoint files, and whole-volume inference.

SegResNet (Myronenko, winner of BraTS 2018) is an encoder-decoder network:

  * the encoder repeatedly halves the volume's resolution while doubling the
    number of feature maps, so deeper layers "see" more context;
  * the decoder upsamples back to full resolution, adding the encoder's
    features at each level (skip connections) to recover fine detail;
  * every block is residual (output = input + learned change), which keeps
    deep 3D networks trainable.

Input : 4 channels (FLAIR, T1, T1ce, T2), shape (B, 4, H, W, D)
Output: 3 channels of raw scores (logits) for TC, WT, ET, same H, W, D.
        sigmoid(logit) > 0.5 means "this voxel belongs to the region".
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import torch
from monai.inferers import sliding_window_inference
from monai.networks.nets import SegResNet

from src.brats.data import MODALITIES, REGIONS


def pick_device() -> torch.device:
    """CUDA GPU (also AMD via ROCm on Linux) if present, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(init_filters: int = 16) -> SegResNet:
    """Create an untrained SegResNet.

    ``init_filters`` sets the network's width: 16 is the standard BraTS
    setting (~4.7M weights); 8 is a tiny version for quick CPU tests.
    """
    return SegResNet(
        spatial_dims=3,
        in_channels=len(MODALITIES),
        out_channels=len(REGIONS),
        init_filters=init_filters,
        blocks_down=(1, 2, 2, 4),
        blocks_up=(1, 1, 1),
        dropout_prob=0.2,
    )


def save_checkpoint(path: str | Path, model: torch.nn.Module, config: dict, **extra) -> None:
    """Save weights plus everything needed to rebuild and reuse the model.

    ``config`` must contain ``init_filters`` and ``roi_size``. ``extra`` holds
    training state (epoch, best_dice, optimizer, ...) used when resuming.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model_state": model.state_dict(), "config": dict(config), **extra}
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)  # atomic: an interrupted save never corrupts the old file


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu") -> tuple[SegResNet, dict]:
    """Rebuild the model from a checkpoint. Returns (model in eval mode, checkpoint dict)."""
    ckpt = torch.load(Path(path), map_location=device, weights_only=True)
    model = build_model(init_filters=ckpt["config"]["init_filters"])
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, ckpt


# Spatial axes of a (B, C, H, W, D) batch: H, W, D.
_SPATIAL_AXES = (2, 3, 4)


def _sliding_window_logits(model, batch, roi_size, device, overlap) -> torch.Tensor:
    """Raw scores for a (1, 4, H, W, D) batch, computed window by window."""
    use_amp = torch.device(device).type == "cuda"
    with torch.autocast(device_type="cuda", enabled=use_amp):
        logits = sliding_window_inference(
            inputs=batch,
            roi_size=roi_size,
            sw_batch_size=1,
            predictor=model,
            overlap=overlap,
        )
    return logits.float()


@torch.no_grad()
def mirrored_views(
    model: torch.nn.Module,
    image: torch.Tensor,
    roi_size: tuple[int, int, int],
    device: torch.device | str,
    overlap: float = 0.5,
    mirror: bool = True,
) -> Iterator[torch.Tensor]:
    """Yield the model's (3, H, W, D) probabilities for the scan as it is, then for its 3 mirror images.

    Each mirrored answer is mirrored back, so all views lie on the same grid.
    One view at a time is computed, so only one is in memory unless the caller
    keeps them. ``mirror=False`` yields only the first view.
    """
    model.eval()
    batch = image.unsqueeze(0).to(device)
    for axis in (None, *_SPATIAL_AXES) if mirror else (None,):
        view = batch if axis is None else torch.flip(batch, dims=(axis,))
        probs = torch.sigmoid(_sliding_window_logits(model, view, roi_size, device, overlap))
        # NaN > 0.5 is False, so a broken output would look like "no tumour". Stop instead.
        if not torch.isfinite(probs).all():
            raise FloatingPointError("Model sayı olmayan (NaN) bir çıktı üretti; sonuç kullanılamaz.")
        yield (probs if axis is None else torch.flip(probs, dims=(axis,)))[0]


@torch.no_grad()
def predict_probabilities(
    model: torch.nn.Module,
    image: torch.Tensor,
    roi_size: tuple[int, int, int],
    device: torch.device | str,
    overlap: float = 0.5,
    tta: bool = False,
) -> torch.Tensor:
    """Per-voxel probability of each region. ``image`` is (4, H, W, D); returns float (3, H, W, D) on CPU.

    A full scan does not fit in GPU memory at once, so the model is slid over
    it in overlapping ``roi_size`` windows and the overlapping predictions are
    averaged (sliding-window inference).

    ``tta`` (test-time augmentation): also predict on the scan mirrored along
    each of the 3 spatial axes, mirror each answer back, and average the 4
    probability maps. Training already showed the model mirrored brains, so
    each mirrored view is a fair "second opinion"; averaging them smooths out
    some one-off mistakes. It costs 4x the time.
    """
    views = mirrored_views(model, image, roi_size, device, overlap, mirror=tta)
    probs = next(views)
    if tta:
        for view in views:
            probs += view
        probs /= 1 + len(_SPATIAL_AXES)
    return probs.cpu()


def predict_regions(
    model: torch.nn.Module,
    image: torch.Tensor,
    roi_size: tuple[int, int, int],
    device: torch.device | str,
    overlap: float = 0.5,
    tta: bool = False,
) -> torch.Tensor:
    """Segment a whole volume. ``image`` is (4, H, W, D); returns bool (3, H, W, D).

    A voxel belongs to a region when its probability is above 0.5.
    See :func:`predict_probabilities` for ``tta``.
    """
    return predict_probabilities(model, image, roi_size, device, overlap, tta) > 0.5
