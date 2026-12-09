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
from pathlib import Path

import numpy as np
from monai.data import DataLoader, Dataset

from src.brats.data import REGIONS, find_cases, load_split, select_cases
from src.brats.metrics import dice_per_region
from src.brats.model import load_checkpoint, pick_device, predict_regions
from src.brats.transforms import eval_transforms

logger = logging.getLogger(__name__)


def evaluate(
    data_dir: str | Path,
    checkpoint: str | Path,
    split_file: str | Path,
    out_dir: str | Path,
    subset: str = "test",
    num_workers: int = 2,
) -> dict:
    """Segment every patient of ``subset`` and compare with the expert masks.

    Writes ``<subset>_per_case.csv`` (one row per patient) and
    ``<subset>_summary.json`` (mean / median / std / min Dice per region).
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
        pred = predict_regions(model, batch["image"][0], roi_size, device)
        scores = dice_per_region(pred.numpy(), batch["label"][0].numpy() > 0.5)
        rows.append({"case_id": case["case_id"], **{f"dice_{r}": s for r, s in zip(REGIONS, scores)}})
        logger.info("%s | Dice TC %.3f WT %.3f ET %.3f", case["case_id"], *scores)

    with open(out / f"{subset}_per_case.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "subset": subset,
        "num_cases": len(rows),
        "checkpoint": str(checkpoint),
        "checkpoint_epoch": ckpt.get("epoch"),
        "dice": {},
    }
    for region in REGIONS:
        values = np.array([row[f"dice_{region}"] for row in rows])
        summary["dice"][region] = {
            "mean": float(values.mean()),
            "median": float(np.median(values)),
            "std": float(values.std()),
            "min": float(values.min()),
        }
    summary["dice_mean"] = float(np.mean([summary["dice"][r]["mean"] for r in REGIONS]))
    (out / f"{subset}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained model on held-out BraTS patients.")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", required=True, help="split.json written by training")
    parser.add_argument("--out-dir", default="runs/segresnet/eval")
    parser.add_argument("--subset", default="test", choices=["test", "val", "train"])
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    summary = evaluate(args.data_dir, args.checkpoint, args.split, args.out_dir, args.subset, args.num_workers)
    print(f"\n{summary['num_cases']} {args.subset} patients")
    for region in REGIONS:
        d = summary["dice"][region]
        print(f"  {region}: mean {d['mean']:.4f} | median {d['median']:.4f} | min {d['min']:.4f}")
    print(f"  Mean Dice: {summary['dice_mean']:.4f}")


if __name__ == "__main__":
    main()
