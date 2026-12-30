"""Do the masks of a data set follow the BraTS 2021 label definition? Checked per source, before training.

    python -m src.brats.label_audit --cases results/v4_veri/brats2023_gli.csv --out results/v4_veri/brats2023_audit.json

BraTS 2021 puts non-enhancing tumour under label 2, BraTS 2020 under label 1. In a tumour that does not enhance the
two are easy to tell apart: under the 2021 definition label 1 (necrosis) is then normally empty as well. The rule was
fixed before any mask was opened (docs/superpowers/specs/2026-12-27-v4-model-tasarim.md, condition 3). It is applied
to every source by itself, because a data set can be a mixture of hospitals that were labelled in different years.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np

COLUMNS = ("case_id", "collection", "label_1", "label_2", "label_3")


def count_labels(mask: np.ndarray) -> dict[str, int]:
    """Voxels per label. Enhancing tumour is 4 in BraTS 2021 files and 3 from 2023 on; both count as label_3."""
    values, counts = np.unique(np.asarray(mask), return_counts=True)
    found = {float(v): int(n) for v, n in zip(values, counts)}
    strange = sorted(set(found) - {0.0, 1.0, 2.0, 3.0, 4.0})
    if strange or {3.0, 4.0} <= set(found):
        raise ValueError(f"Not a BraTS mask: labels {sorted(found)}.")
    return {"label_1": found.get(1.0, 0), "label_2": found.get(2.0, 0), "label_3": found.get(3.0, 0) + found.get(4.0, 0)}


def audit(rows: Iterable[dict]) -> dict[str, dict]:
    """Per collection: how many scans do not enhance, in how many of those label 1 is empty, and the verdict.

    ``2021``: label 1 empty in more than half of them. ``older``: not. ``unknown``: every scan enhances, so this
    check says nothing; such a source is not refused, but it is reported.
    """
    result: dict[str, dict] = {}
    for row in rows:
        entry = result.setdefault(row["collection"], {"scans": 0, "no_enhancement": 0, "of_those_label_1_empty": 0})
        entry["scans"] += 1
        if int(row["label_3"]) == 0:
            entry["no_enhancement"] += 1
            entry["of_those_label_1_empty"] += int(row["label_1"]) == 0
    for entry in result.values():
        n = entry["no_enhancement"]
        entry["verdict"] = "unknown" if not n else "2021" if 2 * entry["of_those_label_1_empty"] > n else "older"
    return dict(sorted(result.items()))


def read_cases(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows or not set(COLUMNS) <= set(rows[0]):
        raise ValueError(f"{path}: expected the columns {', '.join(COLUMNS)}.")
    return rows


def older_scans(rows: list[dict]) -> list[str]:
    """Scans that must not train, because their collection uses the older definition."""
    verdicts = audit(rows)
    return sorted(r["case_id"] for r in rows if verdicts[r["collection"]]["verdict"] == "older")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cases", required=True, help=f"CSV with the columns {', '.join(COLUMNS)}")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    result = audit(read_cases(args.cases))
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for name, entry in result.items():
        print(f"{name:32} {entry}")


if __name__ == "__main__":
    main()
