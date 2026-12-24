"""Score a trained model on the held-out test patients.

    python -m src.brats.evaluate --data-dir /path/to/BraTS --checkpoint runs/segresnet/best_model.pt \
        --split runs/segresnet/split.json --out-dir runs/segresnet/eval

This is the number that matters: the model has never seen these patients,
neither for learning (train) nor for picking the best checkpoint (val).
Run it once, at the end. If you tune the model after looking at this score,
the score stops being an honest estimate.

More options: ``--modalities flair t1ce`` measures the model with only those
sequences, ``--missing-table`` with all 15 combinations, and ``--compare-to
old.csv`` adds a patient-by-patient comparison with an earlier model.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
from pathlib import Path

import nibabel as nib
import numpy as np
from monai.data import DataLoader, Dataset

from src.brats.data import MODALITIES, REGIONS, find_cases, load_split, select_cases
from src.brats.metrics import dice_per_region, hd95_per_region, region_volumes_cm3
from src.brats.missing_table import format_missing_table, keep_modalities, run_missing_table
from src.brats.model import check_modalities, inference_options, load_checkpoint, pick_device, predict_regions
from src.brats.orientation import lps_spacing
from src.brats.paired import bootstrap_mean, format_table, paired_comparison
from src.brats.postprocess import postprocess_limits, postprocess_regions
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


def file_sha256(path: str | Path) -> str:
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


class Segmenter:
    """A checkpoint with everything that belongs to running it: patch size, cropping, clean-up limits."""

    def __init__(self, checkpoint: str | Path, tta: bool = False, min_component_voxels: int = 0):
        self.device = pick_device()
        self.model, self.ckpt = load_checkpoint(checkpoint, self.device)
        self.config, self.tta = self.ckpt["config"], tta
        self.limits = postprocess_limits(self.config, min_component_voxels)
        # With all limits at 0 the raw output is scored, as when the v2 results were published. A checkpoint that
        # stores limits of 0 is treated the same, so that a comparison of two models has one scoring rule.
        self.clean = any(self.limits.values())
        self.signature = {"checkpoint_sha256": file_sha256(checkpoint), "tta": tta, **self.limits}

    def __call__(self, image) -> np.ndarray:
        pred = predict_regions(self.model, image, tuple(self.config["roi_size"]), self.device, tta=self.tta,
                               **inference_options(self.config)).numpy()
        return postprocess_regions(pred, **self.limits) if self.clean else pred


def read_grades(data_dir: str | Path) -> dict[str, str]:
    """``{case_id: "HGG" | "LGG"}`` from the name_mapping.csv that comes with BraTS2020, or {} without it."""
    for path in sorted(Path(data_dir).rglob("name_mapping.csv")):
        with open(path, newline="", encoding="utf-8-sig") as fh:
            rows = list(csv.DictReader(fh))
        if rows and {"Grade", "BraTS_2020_subject_ID"} <= set(rows[0]):
            return {r["BraTS_2020_subject_ID"]: r["Grade"] for r in rows}
    return {}


def _group_stats(rows: list[dict]) -> dict:
    """Mean Dice in the groups where models tend to fail: by true ET size and, if known, by tumour grade."""
    et = [row["true_cm3_ET"] for row in rows]
    groups = {
        "et_absent": [r for r, v in zip(rows, et) if v == 0],
        "et_below_1cm3": [r for r, v in zip(rows, et) if 0 < v < 1],
        "et_1cm3_or_more": [r for r, v in zip(rows, et) if v >= 1],
    }
    for grade in sorted({row["grade"] for row in rows if row.get("grade")}):
        groups[grade] = [row for row in rows if row["grade"] == grade]
    return {name: {"num_cases": len(part), **{r: bootstrap_mean([row[f"dice_{r}"] for row in part]) for r in REGIONS}}
            for name, part in groups.items() if part}


def evaluate(
    data_dir: str | Path,
    checkpoint: str | Path,
    split_file: str | Path,
    out_dir: str | Path,
    subset: str = "test",
    num_workers: int = 2,
    tta: bool = False,
    min_component_voxels: int = 0,
    modalities: tuple[str, ...] | None = None,
) -> dict:
    """Segment every patient of ``subset`` and compare with the expert masks.

    Writes ``<subset>_per_case.csv`` (one row per patient: Dice, HD95,
    predicted and true volume per region) and ``<subset>_summary.json`` (mean /
    median / std / min Dice, HD95 and volume-error statistics per region, plus
    the settings used).

    ``tta`` and ``min_component_voxels`` are the same options as in
    ``predict``; both are off by default. With ``min_component_voxels > 0``
    the masks are also nested (ET in TC in WT) before scoring, exactly as
    ``predict`` saves them. With the defaults the raw model output is scored,
    unless the checkpoint carries clean-up limits above 0 (``tune.py``).

    ``modalities``: measure with only these sequences. Needs a model that
    supports missing ones; otherwise InputError.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    segment = Segmenter(checkpoint, tta, min_component_voxels)
    modalities = tuple(m for m in MODALITIES if modalities is None or m in modalities)
    check_modalities(segment.config, modalities)

    split = load_split(split_file)
    cases = select_cases(find_cases(data_dir), split[subset])
    if not cases:
        raise ValueError(f"No '{subset}' patients from {split_file} were found under {data_dir}.")

    loader = DataLoader(Dataset(cases, eval_transforms()), batch_size=1, num_workers=num_workers)
    grades = read_grades(data_dir)
    rows = []
    for case, batch in zip(cases, loader):
        pred = segment(keep_modalities(batch["image"][0], modalities))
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
            **({"grade": grades.get(case["case_id"], "")} if grades else {}),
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
        "checkpoint_epoch": segment.ckpt.get("epoch"),
        **segment.signature,
        "modalities": list(modalities),
        "supports_missing": bool(segment.config.get("supports_missing", False)),
        "dice": {r: _dice_stats([row[f"dice_{r}"] for row in rows]) for r in REGIONS},
        "hd95": {r: _hd95_stats([row[f"hd95_{r}"] for row in rows]) for r in REGIONS},
        "hd95_convention": HD95_CONVENTION,
        "volume_error_cm3": {
            r: _volume_error_stats([row[f"pred_cm3_{r}"] for row in rows], [row[f"true_cm3_{r}"] for row in rows])
            for r in REGIONS
        },
        "groups": _group_stats(rows),
    }
    summary["dice_mean"] = float(np.mean([summary["dice"][r]["mean"] for r in REGIONS]))
    hd95_means = [summary["hd95"][r]["mean"] for r in REGIONS]
    summary["hd95_mean"] = None if None in hd95_means else float(np.mean(hd95_means))
    (out / f"{subset}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def missing_table(
    data_dir: str | Path, checkpoint: str | Path, split_file: str | Path, out_dir: str | Path, subset: str = "test",
) -> dict:
    """Measure all 15 combinations of present sequences (see ``missing_table.py``). Resumable."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    segment = Segmenter(checkpoint)
    check_modalities(segment.config, MODALITIES[:1])      # refuse a v2 model before any work is done
    cases = select_cases(find_cases(data_dir), load_split(split_file)[subset])
    if not cases:
        raise ValueError(f"No '{subset}' patients from {split_file} were found under {data_dir}.")
    transform = eval_transforms()

    def load(case):
        data = transform({"image": case["image"], "label": case["label"]})
        return data["image"], data["label"].numpy() > 0.5

    return run_missing_table(cases, load, segment, out, subset, segment.signature)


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
    parser.add_argument("--modalities", nargs="+", choices=MODALITIES, default=None,
                        help="Measure with only these sequences (the model must support missing ones)")
    parser.add_argument("--missing-table", action="store_true",
                        help="Measure all 15 combinations of sequences instead of the normal evaluation")
    parser.add_argument("--compare-to", default=None, metavar="CSV",
                        help="Per-case CSV of an earlier model on the same patients; writes <subset>_paired.json")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    if args.missing_table:
        print(format_missing_table(missing_table(args.data_dir, args.checkpoint, args.split, args.out_dir, args.subset)))
        return
    summary = evaluate(
        args.data_dir, args.checkpoint, args.split, args.out_dir, args.subset, args.num_workers,
        tta=args.tta, min_component_voxels=args.min_component_voxels, modalities=args.modalities,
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
    if args.compare_to:
        paired = paired_comparison(args.compare_to, Path(args.out_dir) / f"{args.subset}_per_case.csv")
        (Path(args.out_dir) / f"{args.subset}_paired.json").write_text(json.dumps(paired, indent=2), encoding="utf-8")
        print("\n" + format_table(paired))


if __name__ == "__main__":
    main()
