"""Choose the ET probability threshold on validation patients only (v4.1).

    python -m src.brats.et_threshold --data-dir DATA --checkpoint best_model.pt --split split.json \
        --grades results/v4_veri/utsw.csv --out-dir runs/v4_1 [--shard 0/2]

The rule was written before any threshold was tried:
docs/superpowers/specs/2026-12-28-v4.1-et-esigi.md. Test patients are never read
here and the checkpoint is not changed; the result is a table and a decision.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path

import numpy as np

from src.brats.metrics import dice_per_region
from src.brats.postprocess import postprocess_regions, remove_small_components

logger = logging.getLogger(__name__)

THRESHOLDS = (0.5, 0.4, 0.3, 0.2, 0.1, 0.05)
ET_BLOBS = (100, 0)
BLOB = 100                      # TC and WT, as chosen for v4
CURRENT = (0.5, 100)
MAX_COMMON_LOSS = 0.005
MIN_FEWER_MISSED = 2
MIN_LOWER_GRADE_GAIN = 0.02
MIN_PATIENTS_BETTER = 4
FIELDS = ("case_id", "grade", "threshold", "et_blob", "TC", "WT", "ET", "et_true_voxels", "et_pred_voxels")


def regions_at(probabilities: np.ndarray, threshold: float, et_blob: int) -> np.ndarray:
    """TC, WT, ET masks for one candidate. ``CURRENT`` is exactly what v4 does today.

    A voxel accepted as ET also counts as TC and WT. ET must lie in a WT blob that
    survives the clean-up, so a lone bright speck far from the tumour is not kept.
    """
    if (threshold, et_blob) == CURRENT:
        return postprocess_regions(probabilities > 0.5, BLOB)
    core, whole, enhancing = probabilities[0] > 0.5, probabilities[1] > 0.5, probabilities[2] > threshold
    core = (core & whole) | enhancing
    whole = remove_small_components(whole | core, BLOB)
    enhancing = remove_small_components(enhancing, et_blob) & whole
    core = (remove_small_components(core, BLOB) & whole) | enhancing
    return np.stack([core, whole, enhancing]).astype(np.uint8)


def choose(rows: list[dict]) -> dict:
    """Apply the written rule to the per-patient table."""
    table: dict[tuple[float, int], dict[str, dict]] = {}
    for r in rows:
        table.setdefault((float(r["threshold"]), int(r["et_blob"])), {})[r["case_id"]] = r
    ids = sorted(table[CURRENT])
    if any(sorted(t) != ids for t in table.values()):
        raise ValueError("The candidates were not measured on the same patients.")
    current = table[CURRENT]
    full = [i for i in ids if int(current[i]["et_true_voxels"]) > 0]
    empty = [i for i in ids if int(current[i]["et_true_voxels"]) == 0]
    lower = [i for i in full if str(current[i]["grade"]) in ("2", "3")]

    def values(key, name, among):
        return np.array([float(table[key][i][name]) for i in among])

    report = {}
    for key in table:
        missed = int((values(key, "ET", full) == 0).sum())
        report[key] = {
            "threshold": key[0], "et_blob": key[1], "missed": missed,
            "invented": int((values(key, "et_pred_voxels", empty) > 0).sum()),
            "common": float((values(key, "WT", ids) + values(key, "ET", ids)).mean() / 2),
            "ET_present": float(values(key, "ET", full).mean()),
            "ET_lower_grade": float(values(key, "ET", lower).mean()) if lower else None,
            "lower_grade_better": int((values(key, "ET", lower) > values(CURRENT, "ET", lower)).sum()),
        }
    base = report[CURRENT]
    for row in report.values():
        gain = row["ET_lower_grade"] - base["ET_lower_grade"] if lower else 0.0
        row["conditions"] = {
            "no_more_invented": row["invented"] <= base["invented"],
            "common_kept": row["common"] >= base["common"] - MAX_COMMON_LOSS,
            "evidence": base["missed"] - row["missed"] >= MIN_FEWER_MISSED
                        or (gain >= MIN_LOWER_GRADE_GAIN and row["lower_grade_better"] >= MIN_PATIENTS_BETTER),
        }
    allowed = [k for k in report if k != CURRENT and all(report[k]["conditions"].values())]
    best = min(allowed, default=CURRENT,
               key=lambda k: (report[k]["missed"], -round(report[k]["ET_lower_grade"] or 0, 6), CURRENT[0] - k[0], CURRENT[1] - k[1]))
    return {
        "subset": "val", "num_cases": len(ids), "et_present": len(full), "et_free": len(empty), "lower_grade_et_present": len(lower),
        "changed": best != CURRENT, "chosen": {"threshold": best[0], "et_blob": best[1]},
        "candidates": [report[k] for k in sorted(report, key=lambda k: (-k[0], -k[1]))],
    }


def measure(data_dir: Path, checkpoint: Path, split_file: Path, grades: dict[str, str], shard: tuple[int, int]) -> list[dict]:
    import torch

    from src.brats.data import find_cases, load_split, select_cases
    from src.brats.model import brain_box, inference_options, load_checkpoint, pick_device, predict_probabilities
    from src.brats.transforms import eval_transforms

    device = pick_device()
    model, ckpt = load_checkpoint(checkpoint, device)
    config = ckpt["config"]
    wanted = load_split(split_file)["val"]
    cases = select_cases(find_cases(data_dir), wanted)
    if len(cases) != len(wanted):
        raise ValueError(f"{len(cases)} of {len(wanted)} validation patients were found under {data_dir}.")
    load, rows = eval_transforms(), []
    for number, case in enumerate(cases[shard[0]::shard[1]], 1):
        data = load({"image": case["image"], "label": case["label"]})
        probs = predict_probabilities(model, data["image"], tuple(config["roi_size"]), device, **inference_options(config))
        truth = data["label"] > 0.5
        box = (slice(None), *brain_box(torch.cat([probs > min(THRESHOLDS), truth])))
        p, t = probs[box].numpy(), truth[box].numpy()
        for threshold in THRESHOLDS:
            for et_blob in ET_BLOBS:
                pred = regions_at(p, threshold, et_blob)
                rows.append(dict(zip(FIELDS, (case["case_id"], grades.get(case["case_id"], ""), threshold, et_blob,
                                              *dice_per_region(pred, t), int(t[2].sum()), int(pred[2].sum())))))
        logger.info("%d %s", number, case["case_id"])
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Choose the ET threshold on validation patients.")
    for name in ("--data-dir", "--checkpoint", "--split", "--grades", "--out-dir"):
        parser.add_argument(name, required=True, type=Path)
    parser.add_argument("--shard", default="0/1", help="part/parts, to share the patients between cards")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    with args.grades.open(encoding="utf-8") as f:
        grades = {r["case_id"]: r["grade"] for r in csv.DictReader(f)}
    part, parts = map(int, args.shard.split("/"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = measure(args.data_dir, args.checkpoint, args.split, grades, (part, parts))
    with (args.out_dir / f"per_case_{part}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def decide(out_dir: str | Path) -> dict:
    """Join the parts and write ``karar_val.json``."""
    rows = []
    for path in sorted(Path(out_dir).glob("per_case_*.csv")):
        with path.open(encoding="utf-8") as f:
            rows += list(csv.DictReader(f))
    result = choose(rows)
    (Path(out_dir) / "karar_val.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    main()
