"""Where does the score on UCSF-PDGM get lost: label definition, or the model itself?

    python -m src.brats.label_gap --masks <folder of .npz> --metadata UCSF-PDGM-metadata.csv \
        --own-test results/segresnet_v3/test_per_case.csv --out label_gap.json

The rules were fixed before the numbers were seen: docs/superpowers/specs/2026-12-27-ucsf-etiket-ayristirma.md.
BraTS 2020 files non-enhancing tumour under label 1 (core), UCSF under label 2 (edema). The two cannot be
translated into each other, so only regions that mean the same in both are compared: WT, ET and WT without ET.

Each .npz holds ``pred`` (packed bits of the TC, WT, ET masks), ``shape`` and the expert's ``label`` map.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.brats.data import REGIONS, brats_labels_to_regions
from src.brats.metrics import dice_per_region
from src.brats.postprocess import postprocess_regions

ET_LIMIT = 100      # the only candidate that was tried; it was the best one on our own validation patients


def _ratio(part: float, whole: float) -> float | None:
    return float(part / whole) if whole else None


def measure(pred: np.ndarray, label: np.ndarray) -> dict:
    """All counts and scores of one patient. ``pred`` is (TC, WT, ET), ``label`` the expert's 0/1/2/4 map."""
    pred, truth = pred.astype(bool), brats_labels_to_regions(label) > 0
    row = {f"dice_{r}": v for r, v in zip(REGIONS, dice_per_region(pred, truth))}
    rest_pred, rest_true = pred[1] & ~pred[2], truth[1] & ~truth[2]
    total = int(rest_pred.sum() + rest_true.sum())
    row["dice_WT_without_ET"] = 2 * int((rest_pred & rest_true).sum()) / total if total else 1.0
    row["dice_common"] = (row["dice_WT"] + row["dice_ET"]) / 2

    hit, wrong = int((pred[0] & truth[0]).sum()), pred[0] & ~truth[0]
    row |= {"tc_pred": int(pred[0].sum()), "tc_true": int(truth[0].sum()), "tc_hit": hit,
            "tc_wrong_in_edema": int((wrong & (label == 2)).sum()), "tc_wrong_in_background": int((wrong & (label == 0)).sum())}
    row["tc_precision"], row["tc_recall"] = _ratio(hit, row["tc_pred"]), _ratio(hit, row["tc_true"])
    row["tc_wrong_edema_share"] = _ratio(row["tc_wrong_in_edema"], int(wrong.sum()))

    cleaned = postprocess_regions(pred, 0, ET_LIMIT) > 0
    row |= {"et_pred": int(pred[2].sum()), "et_true": int(truth[2].sum()), "et_pred_limited": int(cleaned[2].sum()),
            "dice_ET_limited": dice_per_region(cleaned, truth)[2]}
    return row


def mean_ci(values: list[float], seed: int = 0, rounds: int = 10_000) -> dict:
    """Mean over patients with a bootstrap 95% interval."""
    x = np.asarray(values, dtype=float)
    means = x[np.random.default_rng(seed).integers(0, len(x), (rounds, len(x)))].mean(axis=1)
    return {"n": len(x), "mean": float(x.mean()), "ci95": np.quantile(means, [0.025, 0.975]).tolist()}


def _median(values: list[float | None]) -> dict:
    known = [v for v in values if v is not None]
    return {"defined_in": len(known), "median": float(np.median(known)) if known else None,
            "mean": float(np.mean(known)) if known else None}


def summarise(rows: list[dict]) -> dict:
    """The three tables for one group of patients."""
    total = {k: sum(r[k] for r in rows) for k in ("tc_pred", "tc_true", "tc_hit", "tc_wrong_in_edema", "tc_wrong_in_background")}
    wrong = total["tc_wrong_in_edema"] + total["tc_wrong_in_background"]
    empty, filled = [r for r in rows if not r["et_true"]], [r for r in rows if r["et_true"]]
    invented = sorted(r["et_pred"] for r in empty if r["et_pred"])
    return {
        "patients": len(rows),
        "dice": {k: mean_ci([r[f"dice_{k}"] for r in rows]) for k in (*REGIONS, "WT_without_ET", "common")},
        "tc": {
            "true_empty": sum(not r["tc_true"] for r in rows), "pred_empty": sum(not r["tc_pred"] for r in rows),
            "precision": _median([r["tc_precision"] for r in rows]), "recall": _median([r["tc_recall"] for r in rows]),
            "pooled_precision": _ratio(total["tc_hit"], total["tc_pred"]),
            "pooled_recall": _ratio(total["tc_hit"], total["tc_true"]),
            "wrong_voxels": wrong, "pooled_share_in_edema": _ratio(total["tc_wrong_in_edema"], wrong),
            "pooled_share_in_background": _ratio(total["tc_wrong_in_background"], wrong),
            "share_in_edema": _median([r["tc_wrong_edema_share"] for r in rows]),
        },
        "et": {
            "true_empty": len(empty), "empty_and_dice_0": len(invented), "invented_voxels": invented,
            "true_present": len(filled), "missed_completely": sum(r["dice_ET"] == 0 for r in filled),
            "dice_when_present": mean_ci([r["dice_ET"] for r in filled]) if filled else None,
            f"limit_{ET_LIMIT}": {
                "dice_ET": mean_ci([r["dice_ET_limited"] for r in rows]),
                "empty_and_dice_0": sum(bool(r["et_pred_limited"]) for r in empty),
                "found_before_lost_now": sum(r["dice_ET"] > 0 and r["dice_ET_limited"] == 0 for r in filled),
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Split the external loss into label definition and model error.")
    parser.add_argument("--masks", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--own-test", required=True, help="test_per_case.csv of the same model")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    with open(args.metadata, newline="", encoding="utf-8-sig") as fh:
        # Follow-up scans have their own rows ("..._FU003d"); only the first scans were measured.
        grades = {int(r["ID"].rsplit("-", 1)[1]): r["WHO CNS Grade"].strip()
                  for r in csv.DictReader(fh) if "_FU" not in r["ID"]}
    rows = []
    for path in sorted(Path(args.masks).glob("*.npz")):
        with np.load(path) as z:
            shape = tuple(z["shape"])
            pred = np.unpackbits(z["pred"], count=int(np.prod(shape))).reshape(shape)
            rows.append({"case_id": path.stem, "grade": grades[int(path.stem.rsplit("-", 1)[1])], **measure(pred, z["label"])})

    with open(args.own_test, newline="", encoding="utf-8") as fh:
        own = [{**r, "dice_common": (float(r["dice_WT"]) + float(r["dice_ET"])) / 2} for r in csv.DictReader(fh)]
    keys = [f"dice_{r}" for r in REGIONS] + ["dice_common"]
    result = {
        "all": summarise(rows),
        "grade_2_3": summarise([r for r in rows if r["grade"] in ("2", "3")]),
        "grade_4": summarise([r for r in rows if r["grade"] == "4"]),
        "own_test": {name: {k: mean_ci([float(r[k]) for r in own if keep(r)]) for k in keys}
                     for name, keep in {"all": lambda r: True, "HGG": lambda r: r.get("grade") == "HGG",
                                        "LGG": lambda r: r.get("grade") == "LGG"}.items() if any(map(keep, own))},
        "per_patient": rows,
    }
    Path(args.out).write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "per_patient"}, indent=1))


if __name__ == "__main__":
    main()
