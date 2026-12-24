"""Where does the model change its mind? (shown as "model kararsızlığı")

The model segments the scan and its 3 mirror images. A mirrored brain is still
the same brain, so a steady model would draw the same tumour 4 times. This
file counts where the 4 drawings differ.

This is NOT a confidence and not a probability of being right: the model can
make the same mistake in all 4 views. It only shows where the drawing depends
on something that should not matter.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from src.brats.data import REGIONS
from src.brats.metrics import region_volumes_cm3
from src.brats.model import check_modalities, inference_options, load_checkpoint, mirrored_views, pick_device
from src.brats.postprocess import postprocess_limits, postprocess_regions
from src.brats.predict import ImagePaths, in_channel_order, load_case, present_modalities, save_on_grid_of


def disagreement(views: list[np.ndarray]) -> np.ndarray:
    """How many views are outvoted at each voxel: 0 all agree, 1 one differs, 2 split in half (4 views).

    ``views`` are (3, ...) region masks. The three regions are voted on
    separately and the largest disagreement counts.
    """
    votes = sum(np.asarray(v).astype(np.uint8) for v in views)
    return np.minimum(votes, len(views) - votes).max(axis=0).astype(np.uint8)


def stability_map(
    checkpoint: str | Path,
    image_paths: ImagePaths,
    out_path: str | Path,
    progress: Callable[[str], None] | None = None,
) -> dict:
    """Write the 0/1/2 disagreement map as NIfTI on the scan's own grid and return its numbers.

    ``progress`` gets "prepare" and "model", as in ``predict_case``. Takes 4x
    as long as a normal prediction. Returns the ``stability`` fields of a case:
    ``{status, error, views, volumes_cm3: {region: {min, max}}, disagree_cm3}``.
    """
    report = progress or (lambda stage: None)
    report("prepare")
    paths = in_channel_order(image_paths)
    image = load_case(paths)
    device = pick_device()
    model, ckpt = load_checkpoint(checkpoint, device)
    config = ckpt["config"]
    check_modalities(config, present_modalities(paths))

    report("model")
    # Each view becomes a mask exactly as in predict_case: threshold 0.5, then postprocessing.
    views = [
        postprocess_regions((probs > 0.5).cpu().numpy(), **postprocess_limits(config))
        for probs in mirrored_views(model, image, tuple(config["roi_size"]), device, **inference_options(config))
    ]
    differs = disagreement(views)
    saved = save_on_grid_of(next(p for p in paths if p), differs, out_path)

    spacing = saved.header.get_zooms()[:3]
    volumes = [region_volumes_cm3(v, spacing) for v in views]
    return {
        "status": "done",
        "error": None,
        "views": len(views),
        "volumes_cm3": {r: {"min": min(v[r] for v in volumes), "max": max(v[r] for v in volumes)} for r in REGIONS},
        "disagree_cm3": float((differs > 0).sum()) * float(np.prod(spacing)) / 1000.0,
    }
