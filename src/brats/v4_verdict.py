"""Does version 4 ship? Applies the four conditions that were fixed before any new data was opened.

    python -m src.brats.v4_verdict --ucsf-old .../v3/external_per_case.csv --ucsf-new .../v4/external_per_case.csv \
        --metadata UCSF-PDGM-metadata.csv --own-old .../v3/test_per_case.csv --own-new .../v4/test_per_case.csv \
        --utsw-old ... --utsw-new ... --out results/segresnet_v4/karar.json

See docs/superpowers/specs/2026-12-27-v4-model-tasarim.md. Both models must be measured on the same patients with the
same masks. UTSW is reported next to the verdict but is not one of the conditions.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

from src.brats.paired import bootstrap_mean, read_rows

MISSED_BY_V3 = 7
UCSF_GRADE4_MARGIN = -0.01
OWN_MARGIN = -0.02
TC_NOTE = ("TC ve üç bölgeli ortalamadaki artış başarı sayılmaz: v3 başka bir etiket tanımıyla eğitildi, "
           "artışın çoğu tanımdan gelir.")


def _number(case_id: str) -> int:
    return int(re.search(r"UCSF-PDGM-(\d+)", case_id)[1])


def read_grades(metadata_csv: str | Path) -> dict[int, str]:
    """WHO grade per UCSF patient number; follow-up rows (``_FU``) are not used."""
    with open(metadata_csv, newline="", encoding="utf-8-sig") as fh:
        return {int(row["ID"].rsplit("-", 1)[-1]): row["WHO CNS Grade"].strip()
                for row in csv.DictReader(fh) if "_FU" not in row["ID"]}


def _common(row: dict) -> float:
    return (float(row["dice_WT"]) + float(row["dice_ET"])) / 2


def _regions(row: dict) -> float:
    return sum(float(row[f"dice_{r}"]) for r in ("TC", "WT", "ET")) / 3


def difference(old: dict[str, dict], new: dict[str, dict], score, ids=None) -> dict:
    """New minus old, patient by patient."""
    if set(old) != set(new):
        raise ValueError(f"The two models were measured on different patients ({len(old)} and {len(new)}).")
    for i in old:       # the same masks too, otherwise the difference is not the model's
        for r in ("WT", "ET"):
            if abs(float(old[i][f"true_cm3_{r}"]) - float(new[i][f"true_cm3_{r}"])) > 0.01:
                raise ValueError(f"{i}: the two models were compared with different masks.")
    ids = sorted(old if ids is None else ids)
    if not ids:
        raise ValueError("No patients in this group.")
    a, b = np.array([score(old[i]) for i in ids]), np.array([score(new[i]) for i in ids])
    return {"n": len(ids), "v3": float(a.mean()), "v4": float(b.mean()), **bootstrap_mean(b - a)}


def missed(rows: dict[str, dict], ids) -> dict:
    present = [i for i in ids if float(rows[i]["true_cm3_ET"]) > 0]
    empty = [i for i in ids if i not in set(present)]
    return {"et_present": len(present), "missed_completely": sum(float(rows[i]["dice_ET"]) == 0 for i in present),
            "et_empty": len(empty), "invented": sum(float(rows[i]["pred_cm3_ET"]) > 0 for i in empty)}


def verdict(ucsf_old: dict, ucsf_new: dict, grades: dict[int, str], own_old: dict, own_new: dict,
            utsw_old: dict | None = None, utsw_new: dict | None = None) -> dict:
    grade = {i: grades.get(_number(i), "") for i in ucsf_old}
    low, high = [i for i in ucsf_old if grade[i] in ("2", "3")], [i for i in ucsf_old if grade[i] == "4"]
    if len(low) + len(high) != len(ucsf_old):
        raise ValueError("A UCSF patient has no grade.")
    main = difference(ucsf_old, ucsf_new, lambda r: float(r["dice_ET"]), low)
    counts = missed(ucsf_new, low)
    grade4 = difference(ucsf_old, ucsf_new, _common, high)
    own = difference(own_old, own_new, _common)
    checks = {
        "1_ucsf_grade_2_3_ET": {**main, "rule": "lower bound > 0", "passed": main["ci95"][0] > 0},
        "2_ucsf_grade_2_3_missed_ET": {**counts, "rule": f"missed <= {MISSED_BY_V3}",
                                       "passed": counts["missed_completely"] <= MISSED_BY_V3},
        "3_ucsf_grade_4_common": {**grade4, "rule": f"lower bound > {UCSF_GRADE4_MARGIN}",
                                  "passed": grade4["ci95"][0] > UCSF_GRADE4_MARGIN},
        "4_own_test_common": {**own, "rule": f"lower bound > {OWN_MARGIN}", "passed": own["ci95"][0] > OWN_MARGIN},
    }
    result = {"ships": all(c["passed"] for c in checks.values()), "conditions": checks,
              "not_a_success_measure": {"note": TC_NOTE, "ucsf_mean_dice": difference(ucsf_old, ucsf_new, _regions),
                                        "v3_missed": missed(ucsf_old, low)}}
    if utsw_old and utsw_new:
        result["utsw_test"] = {"ET": difference(utsw_old, utsw_new, lambda r: float(r["dice_ET"])),
                               "common": difference(utsw_old, utsw_new, _common),
                               "v3": missed(utsw_old, utsw_old), "v4": missed(utsw_new, utsw_new)}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("ucsf-old", "ucsf-new", "metadata", "own-old", "own-new", "out"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--utsw-old")
    parser.add_argument("--utsw-new")
    a = parser.parse_args()
    primary = [{i: r for i, r in read_rows(p).items() if r["group"] == "no_brats21_id"} for p in (a.ucsf_old, a.ucsf_new)]
    utsw = [read_rows(p) if p else None for p in (a.utsw_old, a.utsw_new)]
    result = verdict(*primary, read_grades(a.metadata), read_rows(a.own_old), read_rows(a.own_new), *utsw)
    Path(a.out).write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
