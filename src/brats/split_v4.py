"""Who trains, who validates and who tests version 4, without a patient on both sides.

The rules are fixed in docs/superpowers/specs/2026-12-27-v4-model-tasarim.md:

* BraTS 2023 patients that come from UCSF are left out completely, so that UCSF stays an unseen hospital;
* the 55 patients that tested versions 2 and 3 stay test patients. If one of them cannot be found among the
  BraTS 2023 patients, nothing is written: that patient could be hiding in the training group;
* collections whose masks follow the older label definition do not train (see label_audit.py). Their patients may
  still be test patients, where only regions that mean the same in both definitions count;
* all scans of one patient go to the same group;
* UTSW patients are shared out within each grade, so every group has low-grade tumours.

The order in which patients are drawn comes from a hash of their id, not from a random generator or from file order.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path

from src.brats.data import save_split

VAL_SHARE = 0.10
LOWER_GRADE_TIMES = 3   # v3 trained on 21% lower-grade patients; without this v4 would see 9% (spec, Ek 2)
UTSW_TEST_SHARE = 0.25

_GLI = re.compile(r"BraTS-GLI-(\d{5})-\d{3}")


class SplitError(ValueError):
    """The groups cannot be formed without risking a leak."""


def gli_patient(case_id: str) -> int:
    """Patient number of a BraTS 2023 scan: BraTS-GLI-00002-001 is a later scan of patient 2."""
    match = _GLI.fullmatch(case_id)
    if not match:
        raise SplitError(f"Not a BraTS 2023 glioma scan: {case_id!r}")
    return int(match[1])


def brats21_number(brats21_id: str) -> int:
    """Patient number of a BraTS 2021 id. BraTS 2023 kept these numbers: BraTS2021_00097 is BraTS-GLI-00097."""
    match = re.fullmatch(r"BraTS2021_(\d{5})", brats21_id.strip())
    if not match:
        raise SplitError(f"Not a BraTS 2021 id: {brats21_id!r}")
    return int(match[1])


def _place(patient: str) -> float:
    """A fixed number in [0, 1) for this patient."""
    return int(hashlib.sha256(f"neurascan-v4:{patient}".encode()).hexdigest()[:12], 16) / 16**12


def split_gli(case_ids: Iterable[str], ucsf_brats21_ids: Iterable[str], own_test: Mapping[str, str],
              older_labels: Iterable[str] = ()) -> dict[str, list[str]]:
    """Groups of the BraTS 2023 scans; ``left_out`` lists the UCSF ones and those with older labels.

    ``own_test`` maps each old test patient (BraTS20_Training_xxx) to its BraTS 2021 id. An empty id is an error.
    ``older_labels``: scans whose collection failed the label audit.
    """
    unknown = sorted(old for old, new in own_test.items() if not new or not new.strip())
    if unknown:
        raise SplitError(f"{len(unknown)} old test patients have no BraTS 2021 id, e.g. {unknown[:3]}.")
    test = {brats21_number(i) for i in own_test.values()}
    if len(test) != len(own_test):
        raise SplitError("Two old test patients have the same BraTS 2021 id.")
    ucsf = {brats21_number(i) for i in ucsf_brats21_ids}
    if not ucsf:
        raise SplitError("No UCSF patients were given; they could not be kept out.")

    older = {gli_patient(i) for i in older_labels}
    groups: dict[str, list[str]] = {"train": [], "val": [], "test": [], "left_out": []}
    seen = set()
    for case_id in sorted(set(case_ids)):
        number = gli_patient(case_id)
        seen.add(number)
        if number in ucsf:
            group = "left_out"
        elif number in test:
            group = "test"
        elif number in older:
            group = "left_out"
        else:
            group = "val" if _place(f"gli-{number}") < VAL_SHARE else "train"
        groups[group].append(case_id)
    absent = sorted(test - seen)
    if absent:
        raise SplitError(f"{len(absent)} old test patients are not among the BraTS 2023 scans, e.g. {absent[:3]}.")
    if test & ucsf:
        raise SplitError("An old test patient is also a UCSF patient; check the id tables.")
    return groups


def split_utsw(grades: Mapping[str, str], testable: Iterable[str] | None = None) -> dict[str, list[str]]:
    """Groups of the UTSW patients, shared out within each grade.

    ``testable``: patients whose mask is good enough to be measured against (corrected by hand and not repaired by
    us). Only they can be test patients; another one that would have been drawn trains instead.
    """
    allowed = None if testable is None else set(testable)
    by_grade: dict[str, list[str]] = {}
    for patient, grade in grades.items():
        by_grade.setdefault(grade, []).append(patient)
    groups: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for patients in by_grade.values():
        candidates = [p for p in patients if allowed is None or p in allowed]
        n_test = min(len(candidates), round(len(patients) * UTSW_TEST_SHARE))
        test = set(sorted(candidates, key=lambda p: _place(f"utsw-{p}"))[:n_test])
        rest = sorted((p for p in patients if p not in test), key=lambda p: _place(f"utsw-{p}"))
        n_val = round(len(patients) * VAL_SHARE)
        groups["test"] += test
        groups["val"] += rest[:n_val]
        groups["train"] += rest[n_val:]
    return {name: sorted(ids) for name, ids in groups.items()}


def join(*parts: Mapping[str, list[str]]) -> dict[str, list[str]]:
    """One train / val / test split for ``train.py`` out of several data sets."""
    split = {name: sorted(i for part in parts for i in part[name]) for name in ("train", "val", "test")}
    everyone = [i for ids in split.values() for i in ids]
    if len(everyone) != len(set(everyone)):
        raise SplitError("A scan ended up in two groups.")
    return split


def build(gli_csv: str | Path, own_test_json: str | Path, utsw_json: str | Path) -> tuple[dict[str, list[str]], dict]:
    """The split for ``train.py`` from the three published tables, and a report of who went where and why.

    ``own_test_json`` comes from ``same_scan.find_same``; ``utsw_json`` lists ``case_id``, ``grade`` and ``testable``.
    """
    from src.brats.label_audit import audit, older_scans, read_cases

    scans = read_cases(gli_csv)
    found = json.loads(Path(own_test_json).read_text(encoding="utf-8"))
    own_test = {old: f"BraTS2021_{gli_patient(hit['match']):05d}" if hit["match"] else "" for old, hit in found.items()}
    ucsf = {f"BraTS2021_{gli_patient(s['case_id']):05d}" for s in scans if s["collection"].startswith("UCSF")}
    older = older_scans(scans)
    gli = split_gli([s["case_id"] for s in scans], ucsf, own_test, older)

    patients = json.loads(Path(utsw_json).read_text(encoding="utf-8"))
    utsw = split_utsw({p["case_id"]: p["grade"] or "?" for p in patients}, [p["case_id"] for p in patients if p["testable"]])
    split = join(gli, utsw)
    grade = {p["case_id"]: p["grade"] or "?" for p in patients}
    report = {
        "brats2023": {name: len(ids) for name, ids in gli.items()},
        "brats2023_older_labels": sorted(k for k, v in audit(scans).items() if v["verdict"] == "older"),
        "utsw_by_grade": {name: dict(sorted(Counter(grade[i] for i in ids).items())) for name, ids in utsw.items()},
        "total": {name: len(ids) for name, ids in split.items()},
    }
    return split, report


def repeats(split: Mapping[str, list[str]], grades: Mapping[str, str]) -> dict[str, int]:
    """Training patients of grade 2-3 and how often each is shown per epoch, so that their share stays as in v3."""
    return {i: LOWER_GRADE_TIMES for i in split["train"] if grades.get(i) in {"2", "3"}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gli", default="results/v4_veri/brats2023_gli.csv")
    parser.add_argument("--own-test", default="results/v4_veri/eski_test_hastalari.json")
    parser.add_argument("--utsw", default="results/v4_veri/utsw_hastalar.json")
    parser.add_argument("--out", required=True, help="split.json for train.py; the report is written next to it")
    args = parser.parse_args()
    split, report = build(args.gli, args.own_test, args.utsw)
    save_split(split, args.out)
    grades = {p["case_id"]: p["grade"] for p in json.loads(Path(args.utsw).read_text(encoding="utf-8"))}
    Path(args.out).with_name("repeat.json").write_text(json.dumps(repeats(split, grades), indent=0) + "\n", encoding="utf-8")
    Path(args.out).with_name("split_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
