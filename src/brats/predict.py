"""Segment one patient with a trained model and save the mask as NIfTI.

    python -m src.brats.predict --checkpoint runs/segresnet/best_model.pt \
        --flair p_flair.nii.gz --t1 p_t1.nii.gz --t1ce p_t1ce.nii.gz --t2 p_t2.nii.gz \
        --out p_pred_seg.nii.gz

IMPORTANT: the four scans must be prepared the way BraTS data is: aligned to
each other, skull-stripped, 1 mm voxels. Raw hospital DICOM series are not,
and the model's output on them is not trustworthy until that preprocessing
is added. The axis order of the files does not matter: every scan is turned
into the training layout first, and the mask is turned back.

A sequence may be left out only if the model was trained for it
(``config.supports_missing``); any other model refuses.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from src.brats.data import MODALITIES, regions_to_brats_labels
from src.brats.metrics import region_volumes_cm3
from src.brats.model import check_modalities, inference_options, load_checkpoint, pick_device, predict_regions
from src.brats.orientation import from_lps
from src.brats.postprocess import postprocess_limits, postprocess_regions
from src.brats.transforms import InputError, eval_transforms


# Four paths in the order flair, t1, t1ce, t2 (None = not acquired), or {modality: path} with only those present.
ImagePaths = Sequence["str | Path | None"] | Mapping[str, "str | Path | None"]


def in_channel_order(image_paths: ImagePaths) -> list[str | None]:
    """The paths as the model's four channels, None where a sequence is missing."""
    if isinstance(image_paths, Mapping):
        unknown = sorted(set(image_paths) - set(MODALITIES))
        if unknown:
            raise ValueError(f"Unknown modality {', '.join(unknown)}; expected {', '.join(MODALITIES)}.")
        image_paths = [image_paths.get(m) for m in MODALITIES]
    if len(image_paths) != len(MODALITIES):
        raise ValueError(
            f"Expected {len(MODALITIES)} scans in the order flair, t1, t1ce, t2; got {len(image_paths)}."
        )
    return [None if p is None else str(p) for p in image_paths]


def present_modalities(paths: Sequence[str | None]) -> list[str]:
    return [m for m, p in zip(MODALITIES, paths) if p is not None]


def load_case(image_paths: ImagePaths) -> torch.Tensor:
    """The scans as one normalised (4, H, W, D) tensor in LPS order; a missing sequence is a channel of zeros.

    Raises InputError when the files cannot be analysed (broken voxels, different sizes).
    """
    paths = in_channel_order(image_paths)
    try:
        return eval_transforms(with_label=False)({"image": paths})["image"]
    except RuntimeError as exc:
        # MONAI wraps every error inside a transform; give the caller our own readable one.
        if isinstance(exc.__cause__, InputError):
            raise exc.__cause__ from None
        raise


def save_on_grid_of(reference_path: str | Path, lps_volume: np.ndarray, out_path: str | Path) -> nib.Nifti1Image:
    """Save an LPS uint8 volume on the original voxel grid of ``reference_path``.

    Same grid and same affine as the scan, so viewers (ITK-SNAP, 3D Slicer)
    overlay it exactly on the MRI.
    """
    reference = nib.load(str(reference_path))
    image = nib.Nifti1Image(from_lps(lps_volume.astype(np.uint8), reference.affine), reference.affine)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(image, str(out_path))
    return image


def predict_case(
    checkpoint: str | Path,
    image_paths: ImagePaths,
    out_path: str | Path,
    tta: bool = False,
    min_component_voxels: int = 0,
    progress: Callable[[str], None] | None = None,
) -> dict:
    """Segment one patient.

    Args:
        checkpoint: a ``best_model.pt`` written by training.
        image_paths: the four scans in the order flair, t1, t1ce, t2, with None
            for a missing one; or a dict such as {"flair": path, "t1ce": path}.
            Raises InputError if this model cannot work without the missing ones.
        out_path: where to write the predicted label map (0, 1, 2, 4).
        tta: average the predictions of the scan and its 3 mirror images
            (4x slower). Off by default.
        min_component_voxels: remove blobs smaller than this from each
            region. 0 (default) means the checkpoint's own setting, if it has one.
        progress: called with "prepare" (reading files, loading the model)
            and then "model" (the slow part), so a caller can show the stage.

    Returns:
        ``{"output": path, "volumes_cm3": {"TC": .., "WT": .., "ET": ..},
        "modalities": [sequences used], "postprocess": {limits applied}}``
    """
    report = progress or (lambda stage: None)
    report("prepare")
    paths = in_channel_order(image_paths)
    image = load_case(paths)
    device = pick_device()
    model, ckpt = load_checkpoint(checkpoint, device)
    config = ckpt["config"]
    present = present_modalities(paths)
    check_modalities(config, present)

    report("model")
    regions = predict_regions(model, image, tuple(config["roi_size"]), device, tta=tta,
                              **inference_options(config)).numpy()
    # Always nest ET in TC in WT; the limits come from the checkpoint or the caller.
    limits = postprocess_limits(config, min_component_voxels)
    regions = postprocess_regions(regions, **limits)
    saved = save_on_grid_of(next(p for p in paths if p), regions_to_brats_labels(regions), out_path)

    # Turning the axes changes no voxel count, so the volumes hold for the original grid too.
    return {"output": str(out_path), "volumes_cm3": region_volumes_cm3(regions, saved.header.get_zooms()[:3]),
            "modalities": present, "postprocess": limits}


def main() -> None:
    parser = argparse.ArgumentParser(description="Segment one patient with a trained model.")
    parser.add_argument("--checkpoint", required=True)
    for modality in MODALITIES:
        parser.add_argument(f"--{modality}", help="May be left out only if the model supports missing sequences")
    parser.add_argument("--out", required=True, help="Output NIfTI path for the predicted mask")
    parser.add_argument("--tta", action="store_true",
                        help="Test-time augmentation: average over mirror images (4x slower)")
    parser.add_argument("--min-component-voxels", type=int, default=0,
                        help="Remove blobs smaller than this many voxels from each region (0 = off)")
    args = parser.parse_args()

    try:
        result = predict_case(
            args.checkpoint, [getattr(args, m) for m in MODALITIES], args.out,
            tta=args.tta, min_component_voxels=args.min_component_voxels,
        )
    except InputError as exc:
        raise SystemExit(str(exc)) from exc
    print(f"Saved mask: {result['output']}")
    for region, volume in result["volumes_cm3"].items():
        print(f"  {region}: {volume:.2f} cm3")


if __name__ == "__main__":
    main()
