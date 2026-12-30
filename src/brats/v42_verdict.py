"""Does version 4.2 ship? The four conditions of v4 plus the two added after v4 failed; written before the second look.

    python -m src.brats.v42_verdict --verdict karar.json --ucsf-new .../external_per_case.csv --metadata UCSF.csv --out karar_v42.json

``karar.json`` is the output of ``v4_verdict`` for the new model. Rules: docs/superpowers/specs/2026-12-29-v4.2-tasarim.md.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.brats.paired import read_rows
from src.brats.v4_verdict import _number, missed, read_grades

V3_ET_PRESENT = 0.430       # v3 on the 24 grade 2-3 UCSF patients with ET
MARGIN = 0.02
MAX_INVENTED = 19           # half of v3's 39
NOTE = ("Test ikinci kez kullanıldı ve nereye bakılacağını ilk test söyledi: "
        "bu sonuç bağımsız, yeni bir testte doğrulanmış sayılmaz.")


def verdict_v42(first_four: dict, ucsf_new: dict[str, dict], grades: dict[int, str]) -> dict:
    low = [i for i in ucsf_new if grades.get(_number(i)) in ("2", "3")]
    present = [i for i in low if float(ucsf_new[i]["true_cm3_ET"]) > 0]
    et = float(np.mean([float(ucsf_new[i]["dice_ET"]) for i in present]))
    invented = missed(ucsf_new, low)["invented"]
    checks = {
        **first_four["conditions"],
        "5_ucsf_grade_2_3_ET_present": {"n": len(present), "v3": V3_ET_PRESENT, "v42": et, "passed": et >= V3_ET_PRESENT - MARGIN},
        "6_ucsf_grade_2_3_invented_ET": {"n": len(low) - len(present), "invented": invented, "passed": invented <= MAX_INVENTED},
    }
    return {**first_four, "ships": all(c["passed"] for c in checks.values()), "conditions": checks, "note": NOTE}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("verdict", "ucsf-new", "metadata", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    a = parser.parse_args()
    rows = {i: r for i, r in read_rows(a.ucsf_new).items() if r["group"] == "no_brats21_id"}
    result = verdict_v42(json.loads(a.verdict.read_text(encoding="utf-8")), rows, read_grades(a.metadata))
    a.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
