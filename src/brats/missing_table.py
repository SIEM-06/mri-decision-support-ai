"""How well does the model do when sequences are missing? All 15 combinations, on the same patients.

Used through ``python -m src.brats.evaluate --missing-table``. Each patient is
loaded once and segmented 15 times, with the absent sequences set to zero as
in training. Only a model with ``config.supports_missing`` can be measured.
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from src.brats.augment import modality_subsets
from src.brats.data import MODALITIES, REGIONS
from src.brats.metrics import dice_per_region, region_volumes_cm3
from src.brats.orientation import lps_spacing
from src.brats.paired import bootstrap_mean
from src.brats.postprocess import postprocess_regions

logger = logging.getLogger(__name__)

FIELDS = ["case_id", "modalities", *(f"{kind}_{r}" for kind in ("dice", "pred_cm3", "true_cm3") for r in REGIONS)]


def keep_modalities(image: torch.Tensor, modalities) -> torch.Tensor:
    """The scan as if only ``modalities`` had been acquired: the other channels are zeros."""
    kept = torch.tensor([m in modalities for m in MODALITIES])
    return image * kept.view(-1, 1, 1, 1).to(image)


def run_missing_table(cases, load, segment, out_dir: Path, subset: str, signature: dict) -> dict:
    """Fill ``<subset>_missing_per_case.csv`` and ``<subset>_missing_table.json``; continues an interrupted run.

    ``load(case) -> (image, truth)`` and ``segment(image) -> regions`` come
    from ``evaluate``. ``signature`` identifies model and settings: rows
    written with another one are never mixed in.
    """
    table, stamp = out_dir / f"{subset}_missing_per_case.csv", out_dir / f"{subset}_missing_run.json"
    if table.is_file():
        if not stamp.is_file() or json.loads(stamp.read_text(encoding="utf-8")) != signature:
            raise ValueError(f"{table} was written with another model or other settings. Use another --out-dir.")
    else:
        stamp.write_text(json.dumps(signature), encoding="utf-8")
        with open(table, "w", newline="", encoding="utf-8") as fh:
            csv.DictWriter(fh, FIELDS).writeheader()

    names = {"+".join(s): s for s in modality_subsets()}
    wanted = {c["case_id"] for c in cases}
    rows = _complete_rows(table, set(names), wanted)
    _write(table, rows)
    done = {row["case_id"] for row in rows}
    for number, case in enumerate(cases, 1):
        if case["case_id"] in done:
            continue
        image, truth = load(case)
        spacing = lps_spacing(nib.load(case["image"][0]).affine)
        true_cm3 = region_volumes_cm3(truth, spacing)
        new = []
        for name, kept in names.items():
            pred = segment(keep_modalities(image, kept))
            volumes = region_volumes_cm3(postprocess_regions(pred), spacing)      # nested, as predict saves them
            new.append({"case_id": case["case_id"], "modalities": name,
                        **{f"dice_{r}": d for r, d in zip(REGIONS, dice_per_region(pred, truth))},
                        **{f"pred_cm3_{r}": volumes[r] for r in REGIONS},
                        **{f"true_cm3_{r}": true_cm3[r] for r in REGIONS}})
        with open(table, "a", newline="", encoding="utf-8") as fh:
            csv.DictWriter(fh, FIELDS).writerows(new)
        rows += [{k: str(v) for k, v in row.items()} for row in new]
        logger.info("%d/%d %s: 15 combinations measured", number, len(cases), case["case_id"])

    summary = {"subset": subset, "num_cases": len(wanted), **signature, "combinations": {}}
    for name in names:
        part = [r for r in rows if r["modalities"] == name]
        summary["combinations"][name] = {
            region: {**bootstrap_mean([float(r[f"dice_{region}"]) for r in part]),
                     "median_abs_volume_error_cm3": float(np.median(
                         [abs(float(r[f"pred_cm3_{region}"]) - float(r[f"true_cm3_{region}"])) for r in part]))}
            for region in REGIONS
        }
    (out_dir / f"{subset}_missing_table.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _complete_rows(table: Path, names: set[str], wanted: set[str]) -> list[dict]:
    """Rows of the patients that have all 15 combinations; a half-written patient is measured again."""
    with open(table, newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if None not in r.values() and r["case_id"] in wanted]
    seen: dict[str, set] = {}
    for row in rows:
        seen.setdefault(row["case_id"], set()).add(row["modalities"])
    return [r for r in rows if seen[r["case_id"]] == names]


def _write(table: Path, rows: list[dict]) -> None:
    tmp = table.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(table)


def format_missing_table(summary: dict) -> str:
    """Turkish text table: one line per combination, mean Dice per region."""
    lines = [f"{summary['num_cases']} hasta, ortalama Dice",
             " ".join(f"{m.upper():>5}" for m in MODALITIES) + " |" + "".join(f"{r:>7}" for r in REGIONS)]
    for name, regions in summary["combinations"].items():
        kept = name.split("+")
        marks = " ".join(f"{'var' if m in kept else '-':>5}" for m in MODALITIES)
        lines.append(marks + " |" + "".join(f"{regions[r]['mean']:7.3f}" for r in REGIONS))
    return "\n".join(lines)
