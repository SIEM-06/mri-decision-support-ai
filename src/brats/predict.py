"""Segment one patient with a trained model and save the mask as NIfTI.

    python -m src.brats.predict --checkpoint runs/segresnet/best_model.pt \
        --flair p_flair.nii.gz --t1 p_t1.nii.gz --t1ce p_t1ce.nii.gz --t2 p_t2.nii.gz \
        --out p_pred_seg.nii.gz

IMPORTANT: the four scans must be prepared the way BraTS data is: aligned to
each other, skull-stripped, 1 mm voxels. Raw hospital DICOM series are not,
and the model's output on them is not trustworthy until that preprocessing
is added.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np

from src.brats.data import MODALITIES, regions_to_brats_labels
from src.brats.metrics import region_volumes_cm3
from src.brats.model import load_checkpoint, pick_device, predict_regions
from src.brats.postprocess import postprocess_regions
from src.brats.transforms import eval_transforms


def predict_case(
    checkpoint: str | Path,
    image_paths: list[str],
    out_path: str | Path,
    tta: bool = False,
    min_component_voxels: int = 0,
) -> dict:
    """Segment one patient.

    Args:
        checkpoint: a ``best_model.pt`` written by training.
        image_paths: the four scans in the order flair, t1, t1ce, t2.
        out_path: where to write the predicted label map (0, 1, 2, 4).
        tta: average the predictions of the scan and its 3 mirror images
            (4x slower). Off by default.
        min_component_voxels: remove blobs smaller than this from each
            region. 0 (default) keeps everything.

    Returns:
        ``{"output": path, "volumes_cm3": {"TC": .., "WT": .., "ET": ..}}``
    """
    if len(image_paths) != len(MODALITIES):
        raise ValueError(
            f"Expected {len(MODALITIES)} scans in the order flair, t1, t1ce, t2; got {len(image_paths)}."
        )

    device = pick_device()
    model, ckpt = load_checkpoint(checkpoint, device)
    sample = eval_transforms(with_label=False)({"image": [str(p) for p in image_paths]})
    regions = predict_regions(model, sample["image"], tuple(ckpt["config"]["roi_size"]), device, tta=tta).numpy()
    # Always nest ET in TC in WT; small-blob removal only if asked for.
    regions = postprocess_regions(regions, min_component_voxels)

    # The prediction lives on the same voxel grid as the input scan, so it is
    # saved with the scan's own affine: viewers (ITK-SNAP, 3D Slicer) will
    # overlay it exactly on the MRI.
    reference = nib.load(str(image_paths[0]))
    labels = regions_to_brats_labels(regions)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(labels.astype(np.uint8), reference.affine), str(out_path))

    spacing = tuple(float(z) for z in reference.header.get_zooms()[:3])
    return {"output": str(out_path), "volumes_cm3": region_volumes_cm3(regions, spacing)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Segment one patient with a trained model.")
    parser.add_argument("--checkpoint", required=True)
    for modality in MODALITIES:
        parser.add_argument(f"--{modality}", required=True)
    parser.add_argument("--out", required=True, help="Output NIfTI path for the predicted mask")
    parser.add_argument("--tta", action="store_true",
                        help="Test-time augmentation: average over mirror images (4x slower)")
    parser.add_argument("--min-component-voxels", type=int, default=0,
                        help="Remove blobs smaller than this many voxels from each region (0 = off)")
    args = parser.parse_args()

    result = predict_case(
        args.checkpoint, [getattr(args, m) for m in MODALITIES], args.out,
        tta=args.tta, min_component_voxels=args.min_component_voxels,
    )
    print(f"Saved mask: {result['output']}")
    for region, volume in result["volumes_cm3"].items():
        print(f"  {region}: {volume:.2f} cm3")


if __name__ == "__main__":
    main()
