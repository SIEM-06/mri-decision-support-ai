"""Is the new model really better than the old one? Compare them patient by patient.

    python -m src.brats.paired --old results/segresnet_brats2020/test_per_case.csv \
        --new runs/v3/eval/test_per_case.csv --out runs/v3/eval/paired.json

Both files must describe the *same* patients. Some patients are easy and some
are hard for every model; comparing two averages mixes that difference in.
Taking new minus old for each patient removes it. The bootstrap then shows how
much the mean difference would move with other patients from the same source.
An interval that contains 0 means: this test cannot tell the two models apart.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.brats.data import REGIONS

SEED = 2026
RESAMPLES = 20_000


def read_rows(path: str | Path) -> dict[str, dict]:
    """``{case_id: row}`` of a per-case CSV written by ``evaluate``."""
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    by_id = {row["case_id"]: row for row in rows}
    if not rows or len(by_id) != len(rows):
        raise ValueError(f"{path} is empty or lists a patient twice.")
    return by_id


def bootstrap_mean(values, seed: int = SEED) -> dict:
    """Mean with its 95% interval: patients drawn again and again with replacement."""
    v = np.asarray(values, dtype=float)
    picks = np.random.default_rng(seed).integers(0, len(v), size=(RESAMPLES, len(v)))
    low, high = np.percentile(v[picks].mean(axis=1), [2.5, 97.5])
    return {"mean": float(v.mean()), "ci95": [float(low), float(high)]}


def _difference(old: np.ndarray, new: np.ndarray, higher_is_better: bool) -> dict:
    diff = new - old
    better = diff > 0 if higher_is_better else diff < 0
    worse = diff < 0 if higher_is_better else diff > 0
    result = bootstrap_mean(diff)
    low, high = result["ci95"]
    return {
        "n": len(diff), "old_mean": float(old.mean()), "new_mean": float(new.mean()),
        "mean_difference": result["mean"], "ci95": result["ci95"], "median_difference": float(np.median(diff)),
        "patients_better": int(better.sum()), "patients_worse": int(worse.sum()),
        "interval_contains_zero": bool(low <= 0 <= high),
    }


def paired_comparison(old_csv: str | Path, new_csv: str | Path) -> dict:
    """New minus old for Dice, absolute volume error and HD95. Raises ValueError unless the patients are the same.

    ``dice.mean`` is the average of the three regions per patient. The volume
    error appears only if both files have volumes (the first published CSV does
    not). HD95 uses the patients where it exists for *both* models; ``n`` says how many.
    """
    old, new = read_rows(old_csv), read_rows(new_csv)
    if set(old) != set(new):
        raise ValueError(f"Different patients: {len(set(old) - set(new))} only in the old file, "
                         f"{len(set(new) - set(old))} only in the new one. A paired comparison needs the same ones.")
    ids = sorted(old)

    def column(rows: dict, name: str) -> np.ndarray:
        return np.array([float(rows[i][name]) for i in ids])

    dice = {}
    for region in REGIONS:
        a, b = column(old, f"dice_{region}"), column(new, f"dice_{region}")
        dice[region] = {**_difference(a, b, True),
                        "old_below_half": int((a < 0.5).sum()), "new_below_half": int((b < 0.5).sum())}
    dice["mean"] = _difference(*(np.mean([column(rows, f"dice_{r}") for r in REGIONS], axis=0) for rows in (old, new)),
                               True)

    hd95 = {}
    for region in REGIONS:
        a, b = column(old, f"hd95_{region}"), column(new, f"hd95_{region}")
        both = np.isfinite(a) & np.isfinite(b)
        hd95[region] = {**(_difference(a[both], b[both], False) if both.any() else {"n": 0}),
                        "old_undefined": int((~np.isfinite(a)).sum()), "new_undefined": int((~np.isfinite(b)).sum())}

    volume = None
    needed = [f"{kind}_cm3_{r}" for kind in ("pred", "true") for r in REGIONS]
    if all(name in rows[ids[0]] for rows in (old, new) for name in needed):
        volume = {}
        for region in REGIONS:
            truth = column(new, f"true_cm3_{region}")
            if not np.allclose(truth, column(old, f"true_cm3_{region}"), atol=1e-3):
                raise ValueError("The two files disagree about the true volumes, so they were not measured on the same data.")
            a, b = (np.abs(column(rows, f"pred_cm3_{region}") - truth) for rows in (old, new))
            volume[region] = _difference(a, b, False)
    return {"num_cases": len(ids), "old": str(old_csv), "new": str(new_csv), "seed": SEED, "resamples": RESAMPLES,
            "dice": dice, "abs_volume_error_cm3": volume, "hd95_mm": hd95}


def format_table(result: dict) -> str:
    """The Dice part as a Turkish text table."""
    lines = [f"Aynı {result['num_cases']} hastada yeni - eski (Dice):",
             f"{'bölge':8} {'eski':>6} {'yeni':>6} {'fark':>7}  %95 aralık         daha iyi / kötü"]
    for name in (*REGIONS, "mean"):
        d = result["dice"][name]
        low, high = d["ci95"]
        note = "  (aralık 0'ı içeriyor: fark gösterilemedi)" if d["interval_contains_zero"] else ""
        lines.append(f"{'ortalama' if name == 'mean' else name:8} {d['old_mean']:6.3f} {d['new_mean']:6.3f} "
                     f"{d['mean_difference']:+7.3f}  [{low:+.3f}, {high:+.3f}]   {d['patients_better']} / {d['patients_worse']}{note}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired comparison of two per-case CSV files.")
    parser.add_argument("--old", required=True)
    parser.add_argument("--new", required=True)
    parser.add_argument("--out", required=True, help="JSON file to write")
    args = parser.parse_args()
    result = paired_comparison(args.old, args.new)
    Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(format_table(result))


if __name__ == "__main__":
    main()
