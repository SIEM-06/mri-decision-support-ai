"""Choose the clean-up limits on validation patients and store them in the checkpoint.

    python -m src.brats.tune --data-dir /path/to/BraTS --checkpoint runs/v3/best_model.pt \
        --split runs/v3/split.json --out runs/v3/postprocess_val.json

Some tumours have no enhancing part. If the model still marks a few voxels
there, the patient's ET Dice drops from 1 to 0. Dropping a very small ET fixes
that, but can also hide a real one. So the limit is only accepted if
  * the mean validation Dice of the region rises by at least ``MIN_GAIN``, and
  * no validation patient loses a region that was really there and was found.
Otherwise it stays 0 (off). Test patients are never read here.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch

from src.brats.data import REGIONS, find_cases, load_split, select_cases
from src.brats.metrics import dice_per_region
from src.brats.model import brain_box, inference_options, load_checkpoint, pick_device, predict_regions, save_checkpoint
from src.brats.postprocess import postprocess_regions
from src.brats.transforms import eval_transforms

logger = logging.getLogger(__name__)

COMPONENT_CANDIDATES = (0, 10, 30, 50, 100, 200)
ET_CANDIDATES = (0, 30, 50, 100, 200, 300, 500)
MIN_GAIN = 0.005


def choose_limit(scores: dict[int, np.ndarray], lost: dict[int, int]) -> int:
    """The limit with the best mean score, or 0 if none is both clearly better and harmless.

    ``scores[limit]`` holds one Dice per patient, ``lost[limit]`` the number of
    patients whose real, correctly found region disappears. Ties go to the smaller limit.
    """
    allowed = [limit for limit in sorted(scores) if limit == 0 or lost[limit] == 0]
    best = max(allowed, key=lambda limit: (round(float(scores[limit].mean()), 6), -limit))
    return best if scores[best].mean() - scores[0].mean() >= MIN_GAIN else 0


def _try_limits(patients, component: int, et: int) -> tuple[np.ndarray, np.ndarray]:
    """Dice (patients x regions) with these limits, and where a real region that had been hit disappears."""
    dice = np.array([dice_per_region(postprocess_regions(pred, component, et), truth) for pred, truth, _ in patients])
    before = np.array([b for _, _, b in patients])
    return dice, (dice == 0) & (before > 0)


def tune(data_dir: str | Path, checkpoint: str | Path, split_file: str | Path, out_file: str | Path) -> dict:
    """Try the candidates on the validation patients, write a report and update ``checkpoint`` in place."""
    device = pick_device()
    model, ckpt = load_checkpoint(checkpoint, device)
    config = ckpt["config"]
    cases = select_cases(find_cases(data_dir), load_split(split_file)["val"])
    if not cases:
        raise ValueError(f"No validation patients from {split_file} were found under {data_dir}.")

    load = eval_transforms()
    patients = []
    for number, case in enumerate(cases, 1):
        data = load({"image": case["image"], "label": case["label"]})
        pred = predict_regions(model, data["image"], tuple(config["roi_size"]), device, **inference_options(config))
        truth = data["label"] > 0.5
        # Only the box around predicted and true tumour matters for Dice; small arrays make the search quick.
        box = (slice(None), *brain_box(torch.cat([pred, truth])))
        pred, truth = pred[box].numpy(), truth[box].numpy()
        patients.append((pred, truth, dice_per_region(postprocess_regions(pred), truth)))
        logger.info("%d/%d %s", number, len(cases), case["case_id"])

    # Blob size: judged on the mean of the three regions. Then the ET limit, judged on ET, with that blob size.
    blobs = {c: _try_limits(patients, c, 0) for c in COMPONENT_CANDIDATES}
    component = choose_limit({c: d.mean(axis=1) for c, (d, _) in blobs.items()},
                             {c: int(gone.any(axis=1).sum()) for c, (_, gone) in blobs.items()})
    limits = {e: _try_limits(patients, component, e) for e in ET_CANDIDATES}
    et = choose_limit({e: d[:, 2] for e, (d, _) in limits.items()},
                      {e: int(gone[:, 2].sum()) for e, (_, gone) in limits.items()})

    chosen = {"min_component_voxels": component, "et_min_voxels": et}
    report = {
        "subset": "val", "num_cases": len(cases), "min_gain": MIN_GAIN, "chosen": chosen,
        "component_candidates": {str(c): {**dict(zip(REGIONS, d.mean(axis=0).tolist())),
                                          "patients_losing_a_real_region": int(gone.any(axis=1).sum())}
                                 for c, (d, gone) in blobs.items()},
        "et_candidates": {str(e): {"ET": float(d[:, 2].mean()), "patients_losing_a_real_region": int(gone[:, 2].sum())}
                          for e, (d, gone) in limits.items()},
    }
    extra = {k: v for k, v in ckpt.items() if k not in ("model_state", "config")}
    save_checkpoint(checkpoint, model, {**config, "postprocess": chosen}, **extra)
    # Last, because its presence means "done": a run killed in between is simply repeated.
    Path(out_file).parent.mkdir(parents=True, exist_ok=True)
    Path(out_file).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Choose clean-up limits on validation patients; updates the checkpoint.")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--out", required=True, help="JSON report of every candidate")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    print("Seçilen sınırlar (yalnızca doğrulama hastaları):", tune(args.data_dir, args.checkpoint, args.split, args.out)["chosen"])


if __name__ == "__main__":
    main()
