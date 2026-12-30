"""Patients of version 4.2: the v4 split with a few training patients moved to validation, and new repetition counts.

    python -m src.brats.split_v42 --out results/v42_veri

Rules: docs/superpowers/specs/2026-12-29-v4.2-tasarim.md. Test patients never move. Every v4 validation patient stays
in validation, so v4 and v4.2 can still be compared on those 107.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from collections.abc import Mapping
from pathlib import Path

from src.brats.data import load_split, save_split
from src.brats.split_v4 import SplitError, _place

TINY, SMALL = 50, 1500        # ET voxels (1 mm3). Below TINY a mask is too unsure to stress; below SMALL v4 missed ET.
MOVE = {"small": 4, "large": 2, "none": 4}
TIMES_LOWER_WITH_ET, TIMES_LOWER_OTHER, TIMES_SMALL_ET = 6, 2, 3


def et_kind(voxels: int) -> str:
    if voxels == 0:
        return "none"
    return "tiny" if voxels < TINY else "small" if voxels < SMALL else "large"


def move_to_validation(split: Mapping[str, list[str]], grades: Mapping[str, str], et: Mapping[str, int]) -> dict[str, list[str]]:
    lower = [i for i in split["train"] if grades.get(i) in {"2", "3"}]
    moved: set[str] = set()
    for kind, count in MOVE.items():
        pool = sorted((i for i in lower if et_kind(et[i]) == kind), key=lambda i: _place(f"v42-{i}"))
        if len(pool) <= count:
            raise SplitError(f"Only {len(pool)} lower-grade training patients with ET {kind!r}.")
        moved.update(pool[:count])
    return {"train": [i for i in split["train"] if i not in moved], "val": sorted([*split["val"], *moved]), "test": list(split["test"])}


def repeats(train: list[str], grades: Mapping[str, str], et: Mapping[str, int]) -> dict[str, int]:
    """How often a training patient is shown per epoch; patients that are not listed are shown once."""
    times = {}
    for i in train:
        kind = et_kind(et[i])
        if grades.get(i) in {"2", "3"}:
            times[i] = TIMES_LOWER_WITH_ET if kind in ("small", "large") else TIMES_LOWER_OTHER
        elif kind == "small":
            times[i] = TIMES_SMALL_ET
    return times


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--v4", type=Path, default=Path("results/v4_veri"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    grades, et = {}, {}
    for name in ("utsw.csv", "brats2023_gli.csv"):
        with (args.v4 / name).open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                et[r["case_id"]] = int(r["label_3"])
                grades[r["case_id"]] = r.get("grade") or ""
    split = move_to_validation(load_split(args.v4 / "split.json"), grades, et)
    times = repeats(split["train"], grades, et)

    def table(ids):
        return dict(sorted(Counter(f"{'evre 2-3' if grades[i] in {'2', '3'} else 'diger'}, ET {et_kind(et[i])}" for i in ids).items()))

    report = {name: {"total": len(split[name]), **table(split[name])} for name in ("train", "val")}
    report["shown_per_epoch"] = {"total": sum(times.get(i, 1) for i in split["train"]), **table([i for i in split["train"] for _ in range(times.get(i, 1))])}
    args.out.mkdir(parents=True, exist_ok=True)
    save_split(split, args.out / "split.json")
    (args.out / "repeat.json").write_text(json.dumps(times, indent=0) + "\n", encoding="utf-8")
    (args.out / "split_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
