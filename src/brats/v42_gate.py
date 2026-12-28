"""May the test be opened for version 4.2? The gate on validation patients, written before training ended.

    python -m src.brats.v42_gate --v3 .../v3/test_per_case.csv --v42 .../v42/test_per_case.csv --out kapi.json

Both tables come from ``evaluate.py`` on the validation patients of results/v42_veri/split.json.
Rules: docs/superpowers/specs/2026-12-29-v4.2-tasarim.md.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.brats.data import load_split
from src.brats.paired import read_rows
from src.brats.v4_verdict import _common, missed

ET_MARGIN = 0.02
V4_COMMON = 0.8897807573167807          # v4 on the 107 shared patients, results/segresnet_v4/v4_1_dogrulama
COMMON_MARGIN = 0.01


def gate(v3: dict[str, dict], new: dict[str, dict], grades: dict[str, str], shared: list[str]) -> dict:
    if set(v3) != set(new) or not set(shared) <= set(new):
        raise ValueError("The two models were not measured on the same validation patients.")
    present = [i for i in new if grades.get(i) in ("2", "3") and float(new[i]["true_cm3_ET"]) > 0]
    empty = [i for i in new if float(new[i]["true_cm3_ET"]) == 0]
    if not present or not empty:
        raise ValueError("The gate needs patients with and without ET.")

    def et(rows):
        return float(np.mean([float(rows[i]["dice_ET"]) for i in present]))

    lost = [missed(rows, present)["missed_completely"] for rows in (v3, new)]
    invented = [missed(rows, empty)["invented"] for rows in (v3, new)]
    common = float(np.mean([_common(new[i]) for i in shared]))
    checks = {
        "1_lower_grade_with_ET": {"n": len(present), "missed": lost, "ET": [et(v3), et(new)],
                                  "passed": lost[1] <= lost[0] and et(new) >= et(v3) - ET_MARGIN},
        "2_without_ET": {"n": len(empty), "invented": invented, "passed": invented[1] <= invented[0] / 2},
        "3_common_on_shared": {"n": len(shared), "v4": V4_COMMON, "v42": common, "passed": common >= V4_COMMON - COMMON_MARGIN},
    }
    return {"open_test": all(c["passed"] for c in checks.values()), "order": ["v3", "v4.2"], "conditions": checks}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("v3", "v42", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--results", type=Path, default=Path("results"))
    a = parser.parse_args()
    patients = json.loads((a.results / "v4_veri/utsw_hastalar.json").read_text(encoding="utf-8"))
    result = gate(read_rows(a.v3), read_rows(a.v42), {p["case_id"]: p["grade"] for p in patients},
                  load_split(a.results / "v4_veri/split.json")["val"])
    a.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
