"""External test: patients from another hospital (UCSF-PDGM), never used for training or any choice.

    python -m src.brats.external --data-dir /path/to/UCSF-PDGM --metadata UCSF-PDGM-metadata.csv \
        --checkpoint runs/v3/best_model.pt --out-dir runs/v3/external

Fixed before the first run (docs/MODEL_EGITIMI.md, section 12), and written into the summary:
  * primary group : patients WITHOUT a "BraTS21 ID" in the metadata. The others were
    part of the BraTS 2021 collection and are reported separately.
  * primary metric: mean over patients of the average Dice of TC, WT and ET, with all
    four sequences, no TTA, and the clean-up limits stored in the checkpoint.

Expected data: one folder per examination, ``UCSF-PDGM-0004`` or ``UCSF-PDGM-0004_nifti``,
with ``..._T1``, ``_T1c``, ``_T2``, ``_FLAIR`` and ``_tumor_segmentation`` .nii.gz files; some
releases carry ``_T1_bias``, ``_T1c_bias``, ... as well or instead. This was written from
descriptions of the data set, without access to the files, so nothing is assumed silently:
two files that both fit, mixed variants, other label values or a visible skull are errors.

Each patient's result is one JSON file in ``patients/``. An interrupted run continues where
it stopped, and several processes can share the work (``--shard 0/2`` and ``--shard 1/2``).
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import re
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from src.brats.data import MODALITIES, REGIONS, brats_labels_to_regions
from src.brats.evaluate import Segmenter, _dice_stats, _hd95_stats, _volume_error_stats
from src.brats.metrics import dice_per_region, hd95_per_region, region_volumes_cm3
from src.brats.orientation import lps_spacing, to_lps
from src.brats.paired import bootstrap_mean
from src.brats.postprocess import postprocess_regions
from src.brats.transforms import eval_transforms

logger = logging.getLogger(__name__)

PRIMARY_GROUP = "no_brats21_id"
OTHER_GROUP = "in_brats21"
PRIMARY_METRIC = "dice_mean"

_FOLDER = re.compile(r"^UCSF-PDGM-(\d{3,4})(_FU\w*?)?(?:_nifti)?$", re.IGNORECASE)
_SEQUENCES = {"flair": "FLAIR", "t1": "T1", "t1ce": "T1c", "t2": "T2"}
_VARIANTS = {"plain": "", "bias": "_bias"}
_SEGMENTATION = "tumor_segmentation"


class ExternalDataError(ValueError):
    """The data set does not look as expected; guessing would make the result worthless."""


# ---- finding the files --------------------------------------------------------
def _patient_number(name: str) -> int | None:
    """4 for "UCSF-PDGM-0004" and "UCSF-PDGM-004": the metadata and the folders may pad differently."""
    match = re.match(r"^UCSF-PDGM-(\d{3,4})$", name.strip(), re.IGNORECASE)
    return int(match.group(1)) if match else None


def _files_by_kind(folder: Path) -> dict[str, Path]:
    """``{"T1c_bias": path}``: the part of each file name after the patient id."""
    kinds: dict[str, Path] = {}
    for path in sorted(p for p in folder.iterdir() if p.is_file() and p.name.endswith((".nii.gz", ".nii"))):
        stem = path.name.removesuffix(".gz").removesuffix(".nii")
        kind = re.sub(r"^UCSF-PDGM-\d{3,4}(_FU[^_]*)?_", "", stem, flags=re.IGNORECASE).lower()
        if kind in kinds:
            raise ExternalDataError(f"{folder}: {kinds[kind].name} and {path.name} are the same kind of file.")
        kinds[kind] = path
    return kinds


def find_patients(data_dir: str | Path, variant: str = "auto") -> tuple[list[dict], list[dict], str]:
    """Find one examination per patient. Returns (cases, excluded, variant).

    ``variant``: "plain" uses T1, T1c, ...; "bias" uses T1_bias, T1c_bias, ...
    "auto" takes plain if *every* patient has it, else bias if every patient
    has that, and raises otherwise. All patients get the same variant.

    Follow-up examinations (``_FU`` in the name) are excluded: they may show a
    treated tumour, and one patient must not count twice.
    """
    root = Path(data_dir)
    if not root.is_dir():
        raise ExternalDataError(f"Data folder does not exist: {root}")
    found: dict[int, list[tuple[Path, dict]]] = {}
    excluded = []
    for folder in sorted(p for p in root.rglob("UCSF-PDGM-*") if p.is_dir()):
        match = _FOLDER.match(folder.name)
        if not match:
            continue
        kinds = _files_by_kind(folder)
        if not kinds:
            continue            # a wrapper such as UCSF-PDGM-0004/UCSF-PDGM-0004_nifti/
        if match.group(2):
            excluded.append({"exam": folder.name, "reason": "follow-up examination"})
            continue
        found.setdefault(int(match.group(1)), []).append((folder, kinds))
    if not found:
        raise ExternalDataError(f"No UCSF-PDGM-XXXX folders with NIfTI files under {root}.")

    double = {n: [str(f) for f, _ in folders] for n, folders in found.items() if len(folders) > 1}
    if double:
        raise ExternalDataError(f"Several folders for the same patient, e.g. {next(iter(double.values()))}. Keep one.")

    patients = {n: folders[0] for n, folders in sorted(found.items())}
    without_mask = [folder.name for folder, kinds in patients.values() if _SEGMENTATION not in kinds]
    if without_mask:
        raise ExternalDataError(f"{len(without_mask)} patients have no *_{_SEGMENTATION} file, e.g. {without_mask[:3]}.")

    def complete(kinds: dict, suffix: str) -> bool:
        return all(f"{name}{suffix}".lower() in kinds for name in _SEQUENCES.values())

    lacking = {v: [f.name for f, kinds in patients.values() if not complete(kinds, suffix)]
               for v, suffix in _VARIANTS.items()}
    if variant == "auto":
        usable = [v for v in _VARIANTS if not lacking[v]]
        if not usable:
            raise ExternalDataError(
                f"No file variant is complete for all {len(patients)} patients: 'plain' (T1, T1c, ...) is incomplete for "
                f"{len(lacking['plain'])} (e.g. {lacking['plain'][:3]}), 'bias' (T1_bias, ...) for {len(lacking['bias'])} "
                f"(e.g. {lacking['bias'][:3]}). Choose --variant; patients that lack it are then listed as excluded."
            )
        variant = usable[0]
    cases = []
    for number, (folder, kinds) in patients.items():
        if not complete(kinds, _VARIANTS[variant]):
            excluded.append({"exam": folder.name, "reason": f"sequences incomplete in variant '{variant}'"})
            continue
        cases.append({
            "number": number,
            "case_id": f"UCSF-PDGM-{number:04d}",
            "image": [str(kinds[f"{_SEQUENCES[m]}{_VARIANTS[variant]}".lower()]) for m in MODALITIES],
            "label": str(kinds[_SEGMENTATION]),
        })
    if not cases:
        raise ExternalDataError(f"No patient is complete in variant '{variant}'.")
    return cases, excluded, variant


def read_brats21_ids(metadata_csv: str | Path) -> dict[int, str]:
    """``{patient number: BraTS21 ID}``, with "" for a patient that has none. Refuses unclear tables."""
    with open(metadata_csv, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ExternalDataError(f"No rows in {metadata_csv}.")
    squeeze = {re.sub(r"[^a-z0-9]", "", (name or "").lower()): name for name in rows[0]}
    if "brats21id" not in squeeze or "id" not in squeeze:
        raise ExternalDataError(f"Expected the columns 'ID' and 'BraTS21 ID' in {metadata_csv}; found {list(rows[0])}.")
    ids: dict[int, str] = {}
    for row in rows:
        number = _patient_number(row[squeeze["id"]] or "")
        if number is None:
            continue                # follow-up rows such as UCSF-PDGM-0429_FU003d
        value = (row[squeeze["brats21id"]] or "").strip()
        value = "" if value.lower() in ("nan", "na", "n/a", "none", "-") else value
        if ids.setdefault(number, value) != value:
            raise ExternalDataError(f"Patient {number} has two different BraTS21 IDs in {metadata_csv}.")
    if not any(ids.values()):
        raise ExternalDataError(f"No patient in {metadata_csv} has a BraTS21 ID; the groups cannot be told apart.")
    return ids


# ---- one patient --------------------------------------------------------------
def _read_label(path: str) -> tuple[np.ndarray, nib.Nifti1Image]:
    """The expert mask in LPS order, after checking the label convention."""
    image = nib.load(path)
    raw = np.asanyarray(image.dataobj)
    values = np.unique(raw)
    # BraTS 2020 convention: 1 necrotic core, 2 edema, 4 enhancing. A 3 could mean "enhancing" (BraTS 2023) or
    # something else, and any other value something we do not know. Do not guess.
    if not set(values.tolist()) <= {0, 1, 2, 4}:
        raise ExternalDataError(f"{Path(path).name}: label values {values[:10].tolist()}, expected only 0, 1, 2, 4.")
    if values.max() == 0:
        raise ExternalDataError(f"{Path(path).name}: the expert mask is empty.")
    return to_lps(raw.astype(np.uint8), image.affine)[0], image


def _check_grids(case: dict, label_image) -> None:
    for path in case["image"]:
        image = nib.load(path)
        if image.shape != label_image.shape or not np.allclose(image.affine, label_image.affine, atol=1e-2):
            raise ExternalDataError(f"{Path(path).name} is not on the same grid as the mask "
                                    f"({image.shape} and {label_image.shape}).")
    size = np.array(nib.affines.voxel_sizes(label_image.affine))
    if not np.allclose(size, 1.0, atol=0.05):
        raise ExternalDataError(f"{case['case_id']}: voxels are {size.round(2).tolist()} mm; the model needs 1 mm.")


def _enhancement(image: torch.Tensor, label: np.ndarray) -> float | None:
    """Median T1c brightness of label 4 minus that of labels 1 and 2, in standard deviations.

    Enhancing tumour is by definition brighter there. If most patients come
    out negative, the labels do not mean what we think.
    """
    t1c = image[MODALITIES.index("t1ce")].numpy()
    enhancing, rest = t1c[label == 4], t1c[(label == 1) | (label == 2)]
    return float(np.median(enhancing) - np.median(rest)) if enhancing.size and rest.size else None


def measure_patient(case: dict, segment: Segmenter) -> dict:
    """Segment one patient and compare with the expert mask."""
    label, label_image = _read_label(case["label"])
    _check_grids(case, label_image)
    image = eval_transforms(with_label=False)({"image": case["image"]})["image"]
    air = float((image == 0).all(dim=0).float().mean())
    # Around a skull-stripped brain most of the volume is exactly 0. With skull, or a non-zero background, it is not.
    if air < 0.4:
        raise ExternalDataError(f"{case['case_id']}: only {air:.0%} of the voxels are exactly 0, so the skull does not "
                                "seem to be removed; the model has never seen such scans.")
    started = time.time()
    pred = segment(image)
    seconds = time.time() - started
    truth = brats_labels_to_regions(label) > 0
    spacing = lps_spacing(label_image.affine)
    dice = dice_per_region(pred, truth)
    return {
        "case_id": case["case_id"],
        "group": case["group"],
        "brats21_id": case["brats21_id"],
        "dice_mean": float(np.mean(dice)),
        **{f"dice_{r}": v for r, v in zip(REGIONS, dice)},
        **{f"hd95_{r}": v for r, v in zip(REGIONS, hd95_per_region(pred, truth, spacing))},
        **{f"pred_cm3_{r}": v for r, v in region_volumes_cm3(postprocess_regions(pred), spacing).items()},
        **{f"true_cm3_{r}": v for r, v in region_volumes_cm3(truth, spacing).items()},
        "et_minus_rest_t1c": _enhancement(image, label),
        "seconds": round(seconds, 1),
    }


# ---- the whole run ------------------------------------------------------------
def _write_json(path: Path, content) -> None:
    tmp = path.with_suffix(f".{os.getpid()}.tmp")       # two shards may write the same file
    tmp.write_text(json.dumps(content, indent=2), encoding="utf-8")
    tmp.replace(path)


def _claim_run(out: Path, signature: dict) -> None:
    """Results of two models or settings must never end up in one table."""
    stamp = out / "run.json"
    if stamp.is_file():
        if json.loads(stamp.read_text(encoding="utf-8")) != signature:
            raise ExternalDataError(f"{out} holds results of another model, data variant or setting. Use another --out-dir.")
    else:
        _write_json(stamp, signature)


def _group_summary(rows: list[dict]) -> dict:
    return {
        "num_cases": len(rows),
        "dice_mean": bootstrap_mean([r["dice_mean"] for r in rows]),
        "dice": {r: {**_dice_stats([row[f"dice_{r}"] for row in rows]),
                     "ci95": bootstrap_mean([row[f"dice_{r}"] for row in rows])["ci95"],
                     "below_half": sum(row[f"dice_{r}"] < 0.5 for row in rows)} for r in REGIONS},
        "hd95": {r: _hd95_stats([row[f"hd95_{r}"] for row in rows]) for r in REGIONS},
        "volume_error_cm3": {r: _volume_error_stats([row[f"pred_cm3_{r}"] for row in rows],
                                                    [row[f"true_cm3_{r}"] for row in rows]) for r in REGIONS},
    }


def summarise(out_dir: str | Path, cases: list[dict], excluded: list[dict], signature: dict) -> dict:
    """Collect the finished patients into external_per_case.csv and external_summary.json."""
    out = Path(out_dir)
    rows, failed, waiting = [], [], 0
    for case in cases:
        path = out / "patients" / f"{case['case_id']}.json"
        if not path.is_file():
            waiting += 1
            continue
        row = json.loads(path.read_text(encoding="utf-8"))
        if "error" in row:
            failed.append(row)
        else:
            # JSON has no NaN: an undefined HD95 is stored as null.
            rows.append({k: math.nan if v is None and k.startswith("hd95_") else v for k, v in row.items()})
    contrast = [r["et_minus_rest_t1c"] for r in rows if r["et_minus_rest_t1c"] is not None]
    brighter = float(np.mean(np.array(contrast) > 0)) if contrast else None
    summary = {
        **signature,
        "primary_group": PRIMARY_GROUP, "primary_metric": PRIMARY_METRIC,
        "complete": waiting == 0, "num_waiting": waiting,
        "groups": {g: _group_summary(part) for g in (PRIMARY_GROUP, OTHER_GROUP) if (part := [r for r in rows if r["group"] == g])},
        "label_check": {
            "allowed_values": [0, 1, 2, 4], "meaning": {"1": "necrotic core", "2": "edema", "4": "enhancing"},
            "patients_with_label_4": len(contrast), "share_where_label_4_is_brighter_on_t1c": brighter,
            "suspicious": brighter is not None and brighter < 0.7,
        },
        "failed": failed, "excluded": excluded,
        "patients": {g: [c["case_id"] for c in cases if c["group"] == g] for g in (PRIMARY_GROUP, OTHER_GROUP)},
    }
    if rows:
        tmp = out / f"external_per_case.{os.getpid()}.tmp"
        with open(tmp, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(out / "external_per_case.csv")
    _write_json(out / "external_summary.json", summary)
    return summary


def run_external(
    data_dir: str | Path,
    metadata_csv: str | Path,
    checkpoint: str | Path,
    out_dir: str | Path,
    variant: str = "auto",
    shard: tuple[int, int] = (0, 1),
    max_hours: float | None = None,
    limit: int | None = None,
) -> dict:
    """Measure every patient that has no result yet; the primary group first. Returns the summary so far.

    A patient whose files cannot be used is recorded with the reason and is not
    scored. If the first five all fail, something is wrong with the data set as
    a whole and the run stops. ``limit`` measures only the first N patients
    (a trial); ``summary["complete"]`` then stays false.
    """
    cases, excluded, variant = find_patients(data_dir, variant)
    ids = read_brats21_ids(metadata_csv)
    unknown = [c["case_id"] for c in cases if c["number"] not in ids]
    if unknown:
        raise ExternalDataError(f"{len(unknown)} patients are not in {metadata_csv}, e.g. {unknown[:3]}; "
                                "their group is unknown.")
    for case in cases:
        case["brats21_id"] = ids[case["number"]]
        case["group"] = OTHER_GROUP if case["brats21_id"] else PRIMARY_GROUP
    cases.sort(key=lambda c: (c["group"] != PRIMARY_GROUP, c["number"]))

    out = Path(out_dir)
    (out / "patients").mkdir(parents=True, exist_ok=True)
    segment = Segmenter(checkpoint)
    signature = {**segment.signature, "variant": variant}
    _claim_run(out, signature)

    started, seconds, failures, successes = time.time(), [], [], 0
    mine = cases[:limit][shard[0] :: shard[1]]
    for number, case in enumerate(mine, 1):
        path = out / "patients" / f"{case['case_id']}.json"
        # A patient that failed is tried again: the reason may have been fixed since.
        if path.is_file() and "error" not in json.loads(path.read_text(encoding="utf-8")):
            successes += 1
            continue
        if max_hours is not None and time.time() - started + 1.5 * max(seconds, default=0) > max_hours * 3600:
            logger.info("Time budget reached; run again to continue.")
            break
        t0 = time.time()
        try:
            row = measure_patient(case, segment)
            successes += 1
            row = {k: None if isinstance(v, float) and math.isnan(v) else v for k, v in row.items()}
            logger.info("%d/%d %s [%s] Dice TC %.3f WT %.3f ET %.3f | %.0fs", number, len(mine), case["case_id"],
                        case["group"], row["dice_TC"], row["dice_WT"], row["dice_ET"], time.time() - t0)
        # Broken files and unexpected contents; anything else is a bug and should stop the run.
        except (ValueError, OSError, EOFError, RuntimeError) as exc:
            if isinstance(exc, torch.OutOfMemoryError):
                raise
            row = {"case_id": case["case_id"], "group": case["group"], "error": str(exc.__cause__ or exc)}
            failures.append(row["error"])
            logger.error("%s could not be measured: %s", case["case_id"], row["error"])
            if len(failures) >= 5 and successes == 0:
                raise ExternalDataError(f"The first {len(failures)} patients all failed. Last reason: {row['error']}") from exc
        seconds.append(time.time() - t0)
        _write_json(path, row)
    return summarise(out, cases, excluded, signature)


def format_summary(summary: dict) -> str:
    titles = {PRIMARY_GROUP: "ANA GRUP: BraTS 2021 kimliği olmayanlar", OTHER_GROUP: "Ayrı grup: BraTS 2021'de de bulunanlar"}
    lines = [] if summary["complete"] else [f"YARIM SONUÇ: {summary['num_waiting']} hasta henüz ölçülmedi."]
    for name, group in summary["groups"].items():
        low, high = group["dice_mean"]["ci95"]
        lines.append(f"{titles[name]} ({group['num_cases']} hasta)")
        lines.append(f"  ortalama Dice (ana ölçüt): {group['dice_mean']['mean']:.3f}  %95 aralık [{low:.3f}, {high:.3f}]")
        for region in REGIONS:
            d, v = group["dice"][region], group["volume_error_cm3"][region]
            lines.append(f"  {region}: Dice {d['mean']:.3f} [{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}], 0,5 altı {d['below_half']} hasta, "
                         f"mutlak hacim hatası medyanı {v['median_abs_error']:.2f} cm³")
    check = summary["label_check"]
    if check["suspicious"]:
        lines.append("DİKKAT: etiket 4 çoğu hastada T1c'de parlak değil; etiket düzeni farklı olabilir. Sonucu kullanma.")
    lines.append(f"Ölçülemeyen: {len(summary['failed'])}, baştan dışarıda bırakılan: {len(summary['excluded'])}")
    return "\n".join(lines)


def _shard(text: str) -> tuple[int, int]:
    index, count = (int(part) for part in text.split("/"))
    if not 0 <= index < count:
        raise argparse.ArgumentTypeError("use 0/2, 1/2, ...")
    return index, count


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure a model on the external UCSF-PDGM patients.")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--metadata", required=True, help="CSV with the columns 'ID' and 'BraTS21 ID'")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--variant", choices=["auto", *_VARIANTS], default="auto")
    parser.add_argument("--shard", type=_shard, default=(0, 1), help="i/n: this process takes every n-th patient")
    parser.add_argument("--threads", type=int, default=None, help="CPU threads of this process")
    parser.add_argument("--max-hours", type=float, default=None)
    parser.add_argument("--limit", type=int, default=None, help="Only the first N patients (trial)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    if args.threads:
        torch.set_num_threads(args.threads)
    try:
        summary = run_external(args.data_dir, args.metadata, args.checkpoint, args.out_dir, args.variant, args.shard,
                               args.max_hours, args.limit)
    except ExternalDataError as exc:
        raise SystemExit(f"DURDU: {exc}") from exc
    print(format_summary(summary))


if __name__ == "__main__":
    main()
