"""Score a trained model on the held-out test patients.

    python -m src.brats.evaluate --data-dir /path/to/BraTS --checkpoint runs/segresnet/best_model.pt \
        --split runs/segresnet/split.json --out-dir runs/segresnet/eval

This is the number that matters: the model has never seen these patients,
neither for learning (train) nor for picking the best checkpoint (val).
Run it once, at the end. If you tune the model after looking at this score,
the score stops being an honest estimate.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
from pathlib import Path

import nibabel as nib
import numpy as np
from monai.data import DataLoader, Dataset

from src.brats.data import REGIONS, find_cases, load_split, select_cases
from src.brats.metrics import dice_per_region, hd95_per_region, region_volumes_cm3
from src.brats.model import load_checkpoint, pick_device, predict_regions
from src.brats.orientation import lps_spacing
from src.brats.postprocess import postprocess_regions
from src.brats.transforms import eval_transforms

logger = logging.getLogger(__name__)

# Written into the summary so anyone reading it knows how empty masks were scored.
HD95_CONVENTION = (
    "HD95 in mm. Region empty in both prediction and truth: 0. "
    "Region empty in exactly one of them: undefined (NaN in the CSV), "
    "left out of mean/median/std/min/max and counted in num_undefined."
)


def _dice_stats(values: list[float]) -> dict:
    v = np.array(values, dtype=float)
    return {"mean": float(v.mean()), "median": float(np.median(v)), "std": float(v.std()), "min": float(v.min())}


def _hd95_stats(values: list[float]) -> dict:
    """Statistics over the finite HD95 values only; undefined cases are counted, not averaged."""
    v = np.array(values, dtype=float)
    finite = v[np.isfinite(v)]
    stats = {"num_finite": int(finite.size), "num_undefined": int(v.size - finite.size)}
    if finite.size == 0:
        # JSON has no NaN; None ("null") honestly says "no value".
        return {"mean": None, "median": None, "std": None, "min": None, "max": None, **stats}
    return {
        "mean": float(finite.mean()),
        "median": float(np.median(finite)),
        "std": float(finite.std()),
        "min": float(finite.min()),
        "max": float(finite.max()),  # for a distance, max is the worst case
        **stats,
    }


def _volume_error_stats(predicted: list[float], true: list[float]) -> dict:
    """How far the measured volumes are from the expert's, in cm³.

    ``mean_error`` keeps the sign (positive = the model draws too much on
    average), so over- and underestimates can cancel out. The absolute errors
    show the usual size of a mistake. Percentages need a true volume above 0,
    so patients without the region are left out there and counted.
    """
    p, t = np.array(predicted, dtype=float), np.array(true, dtype=float)
    error, present = p - t, t > 0
    percent = np.abs(error[present]) / t[present] * 100.0
    return {
        "mean_error": float(error.mean()),
        "mean_abs_error": float(np.abs(error).mean()),
        "median_abs_error": float(np.median(np.abs(error))),
        "max_abs_error": float(np.abs(error).max()),
        "median_abs_percent": float(np.median(percent)) if present.any() else None,
        "num_true_zero": int((~present).sum()),
    }


def evaluate(
    data_dir: str | Path,
    checkpoint: str | Path,
    split_file: str | Path,
    out_dir: str | Path,
    subset: str = "test",
    num_workers: int = 2,
    tta: bool = False,
    min_component_voxels: int = 0,
) -> dict:
    """Segment every patient of ``subset`` and compare with the expert masks.

    Writes ``<subset>_per_case.csv`` (one row per patient: Dice, HD95,
    predicted and true volume per region) and ``<subset>_summary.json`` (mean /
    median / std / min Dice, HD95 and volume-error statistics per region, plus
    the settings used).

    ``tta`` and ``min_component_voxels`` are the same options as in
    ``predict``; both are off by default. With ``min_component_voxels > 0``
    the masks are also nested (ET in TC in WT) before scoring, exactly as
    ``predict`` saves them. With the defaults the raw model output is scored.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = pick_device()

    model, ckpt = load_checkpoint(checkpoint, device)
    roi_size = tuple(ckpt["config"]["roi_size"])

    split = load_split(split_file)
    cases = select_cases(find_cases(data_dir), split[subset])
    if not cases:
        raise ValueError(f"No '{subset}' patients from {split_file} were found under {data_dir}.")

    loader = DataLoader(Dataset(cases, eval_transforms()), batch_size=1, num_workers=num_workers)
    rows = []
    for case, batch in zip(cases, loader):
        pred = predict_regions(model, batch["image"][0], roi_size, device, tta=tta).numpy()
        if min_component_voxels > 0:
            pred = postprocess_regions(pred, min_component_voxels)
        truth = batch["label"][0].numpy() > 0.5
        # The transforms drop the file header, so read the voxel size (mm) from the scan itself,
        # in the axis order the transforms use.
        spacing = lps_spacing(nib.load(case["image"][0]).affine)
        # predict saves nested masks, so the volumes a user sees are the nested ones. Measure those.
        nested = postprocess_regions(pred)
        dice = dice_per_region(pred, truth)
        hd95 = hd95_per_region(pred, truth, spacing)
        rows.append({
            "case_id": case["case_id"],
            **{f"dice_{r}": s for r, s in zip(REGIONS, dice)},
            **{f"hd95_{r}": h for r, h in zip(REGIONS, hd95)},
            # New columns go last, so files written before they existed are read the same way.
            **{f"pred_cm3_{r}": v for r, v in region_volumes_cm3(nested, spacing).items()},
            **{f"true_cm3_{r}": v for r, v in region_volumes_cm3(truth, spacing).items()},
        })
        logger.info("%s | Dice TC %.3f WT %.3f ET %.3f | HD95 TC %.1f WT %.1f ET %.1f mm",
                    case["case_id"], *dice, *hd95)

    with open(out / f"{subset}_per_case.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)  # undefined HD95 is written as "nan"

    summary = {
        "subset": subset,
        "num_cases": len(rows),
        "checkpoint": str(checkpoint),
        "checkpoint_epoch": ckpt.get("epoch"),
        "tta": tta,
        "min_component_voxels": min_component_voxels,
        "dice": {r: _dice_stats([row[f"dice_{r}"] for row in rows]) for r in REGIONS},
        "hd95": {r: _hd95_stats([row[f"hd95_{r}"] for row in rows]) for r in REGIONS},
        "hd95_convention": HD95_CONVENTION,
        "volume_error_cm3": {
            r: _volume_error_stats([row[f"pred_cm3_{r}"] for row in rows], [row[f"true_cm3_{r}"] for row in rows])
            for r in REGIONS
        },
    }
    summary["dice_mean"] = float(np.mean([summary["dice"][r]["mean"] for r in REGIONS]))
    hd95_means = [summary["hd95"][r]["mean"] for r in REGIONS]
    summary["hd95_mean"] = None if None in hd95_means else float(np.mean(hd95_means))
    (out / f"{subset}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _fmt_mm(value: float | None) -> str:
    return "n/a" if value is None or math.isnan(value) else f"{value:.2f} mm"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained model on held-out BraTS patients.")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", required=True, help="split.json written by training")
    parser.add_argument("--out-dir", default="runs/segresnet/eval")
    parser.add_argument("--subset", default="test", choices=["test", "val", "train"])
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--tta", action="store_true",
                        help="Test-time augmentation: average over mirror images (4x slower)")
    parser.add_argument("--min-component-voxels", type=int, default=0,
                        help="Remove blobs smaller than this many voxels from each region (0 = off)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    summary = evaluate(
        args.data_dir, args.checkpoint, args.split, args.out_dir, args.subset, args.num_workers,
        tta=args.tta, min_component_voxels=args.min_component_voxels,
    )
    print(f"\n{summary['num_cases']} {args.subset} patients")
    for region in REGIONS:
        d, h = summary["dice"][region], summary["hd95"][region]
        print(f"  {region}: Dice mean {d['mean']:.4f} | median {d['median']:.4f} | min {d['min']:.4f}"
              f" || HD95 mean {_fmt_mm(h['mean'])} | median {_fmt_mm(h['median'])}"
              f" | undefined in {h['num_undefined']} case(s)")
        v = summary["volume_error_cm3"][region]
        print(f"      volume: mean error {v['mean_error']:+.2f} cm3 | median absolute error {v['median_abs_error']:.2f} cm3")
    print(f"  Mean Dice: {summary['dice_mean']:.4f} | Mean HD95: {_fmt_mm(summary['hd95_mean'])}")


if __name__ == "__main__":
    main()
