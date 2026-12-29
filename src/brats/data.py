"""BraTS dataset handling: find cases on disk, split by patient, convert labels.

BraTS (2020 layout) stores one folder per patient:

    BraTS20_Training_001/
        BraTS20_Training_001_flair.nii   FLAIR  - edema shows up bright
        BraTS20_Training_001_t1.nii      T1     - anatomy
        BraTS20_Training_001_t1ce.nii    T1 + contrast - enhancing tumour is bright
        BraTS20_Training_001_t2.nii      T2     - fluid is bright
        BraTS20_Training_001_seg.nii     expert-drawn mask (the "ground truth")

All four scans of a patient are already aligned, skull-stripped and resampled
to 1 mm voxels (240 x 240 x 155), so they can be stacked as 4 input channels.
"""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# Channel order fed to the model. Never change it after training a model:
# the weights learn "channel 0 is FLAIR", and so on.
MODALITIES = ("flair", "t1", "t1ce", "t2")

# How the files of each sequence end. BraTS 2023 and later renamed them: BraTS-GLI-00002-000-t2f.nii.gz is the FLAIR.
_FILE_ENDINGS = {"flair": ("flair", "t2f"), "t1": ("t1", "t1n"), "t1ce": ("t1ce", "t1c"), "t2": ("t2", "t2w")}

# The three overlapping regions BraTS is scored on (output channel order).
REGIONS = ("TC", "WT", "ET")

_NIFTI_SUFFIXES = (".nii.gz", ".nii")


def _nifti_files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.name.endswith(_NIFTI_SUFFIXES))


def _stem(path: Path) -> str:
    name = path.name
    for suffix in _NIFTI_SUFFIXES:
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def _ends_with(path: Path, endings: tuple[str, ...]) -> bool:
    return _stem(path).lower().endswith(tuple(f"{mark}{e}" for mark in "_-" for e in endings))


def _case_from_folder(folder: Path) -> dict | None:
    """Build one case entry from a patient folder, or None if it is incomplete."""
    files = _nifti_files(folder)
    by_modality: dict[str, Path] = {}
    for modality in MODALITIES:
        matches = [f for f in files if _ends_with(f, _FILE_ENDINGS[modality])]
        if matches:
            by_modality[modality] = matches[0]

    if not by_modality:
        return None  # not a patient folder at all
    missing = [m for m in MODALITIES if m not in by_modality]
    if missing:
        logger.warning("Skipping %s: missing modality %s", folder.name, ", ".join(missing))
        return None

    # The mask is normally "*_seg", but at least one official BraTS2020 case
    # (355) names it "..._Segm.nii", so fall back to any other file with "seg".
    used = set(by_modality.values())
    seg = [f for f in files if _ends_with(f, ("seg",))]
    if not seg:
        seg = [f for f in files if f not in used and "seg" in f.name.lower()]
    if not seg:
        logger.warning("Skipping %s: no segmentation file", folder.name)
        return None

    return {
        "case_id": folder.name,
        "image": [str(by_modality[m]) for m in MODALITIES],
        "label": str(seg[0]),
    }


def find_cases(data_dir: str | Path) -> list[dict]:
    """Find every complete BraTS case under ``data_dir`` (searched recursively).

    Returns a list sorted by case id. Each item is
    ``{"case_id": str, "image": [flair, t1, t1ce, t2 paths], "label": seg path}``.
    """
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Data folder does not exist: {root}")

    cases = []
    for folder in sorted(p for p in [root, *root.rglob("*")] if p.is_dir()):
        case = _case_from_folder(folder)
        if case is not None:
            cases.append(case)

    ids = [c["case_id"] for c in cases]
    double = sorted({i for i in ids if ids.count(i) > 1})
    if double:
        # Two copies of the data set in one folder: every average would count these patients twice.
        raise ValueError(f"{len(double)} patients appear more than once under {root}, e.g. {double[:3]}. Point to one copy.")

    if not cases:
        raise FileNotFoundError(
            f"No BraTS cases found under {root}. Expected patient folders containing "
            "*_flair, *_t1, *_t1ce, *_t2 and *_seg NIfTI files (or -t2f, -t1n, -t1c, -t2w and -seg)."
        )
    return sorted(cases, key=lambda c: c["case_id"])


def split_cases(
    case_ids: list[str],
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 42,
) -> dict[str, list[str]]:
    """Split patients into train / val / test, reproducibly.

    The split is by *patient*, never by slice: if slices of one patient landed
    in both train and test, the model would be tested on a brain it has already
    seen and the score would look better than it really is.

    * train - the model learns from these
    * val   - used during training to pick the best checkpoint
    * test  - touched only once, at the very end, for the honest final score
    """
    ids = sorted(set(case_ids))
    if len(ids) < 3:
        raise ValueError("Need at least 3 cases to make a train/val/test split.")
    random.Random(seed).shuffle(ids)

    n_val = max(1, round(len(ids) * val_fraction))
    n_test = max(1, round(len(ids) * test_fraction))
    test = ids[:n_test]
    val = ids[n_test : n_test + n_val]
    train = ids[n_test + n_val :]
    if not train:
        raise ValueError("Split left no training cases; lower val/test fractions.")
    return {"train": sorted(train), "val": sorted(val), "test": sorted(test)}


def save_split(split: dict[str, list[str]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split, indent=2), encoding="utf-8")


def load_split(path: str | Path) -> dict[str, list[str]]:
    """Read a split; refuses one that lists a patient in two groups, because the test score would then mean nothing."""
    split = json.loads(Path(path).read_text(encoding="utf-8"))
    everyone = [case_id for ids in split.values() for case_id in ids]
    if len(set(everyone)) != len(everyone):
        raise ValueError(f"{path} lists a patient more than once; train, val and test must not overlap.")
    return split


def select_cases(cases: list[dict], case_ids: list[str]) -> list[dict]:
    """Keep only the cases whose id is in ``case_ids``."""
    wanted = set(case_ids)
    absent = wanted - {c["case_id"] for c in cases}
    if absent:
        logger.warning("%d of %d patients are not in the data folder, e.g. %s", len(absent), len(wanted), sorted(absent)[:3])
    return [c for c in cases if c["case_id"] in wanted]


def brats_labels_to_regions(label: np.ndarray) -> np.ndarray:
    """Turn a BraTS label map into 3 overlapping yes/no masks.

    Mask voxel values: 0 background, 1 necrotic core, 2 edema and non-enhancing tumour, 4 enhancing
    tumour (newer BraTS releases use 3 instead of 4; both are accepted).

    Output channels, stacked on a new first axis:
      0 TC  tumour core      = necrotic core + enhancing   (what a surgeon removes)
      1 WT  whole tumour     = core + edema + enhancing    (full extent)
      2 ET  enhancing tumour = enhancing only              (active part)
    """
    label = np.asarray(label)
    enhancing = (label == 4) | (label == 3)
    core = (label == 1) | enhancing
    whole = core | (label == 2)
    return np.stack([core, whole, enhancing]).astype(np.uint8)


def enforce_nesting(regions: np.ndarray) -> np.ndarray:
    """Make predicted masks anatomically consistent: ET inside TC inside WT.

    The model predicts the three regions independently, so it can output
    "core" where it did not output "tumour". Such voxels are dropped, so the
    saved label map and the reported volumes always agree with each other.
    """
    regions = np.asarray(regions).astype(bool)
    whole = regions[1]
    core = regions[0] & whole
    enhancing = regions[2] & core
    return np.stack([core, whole, enhancing]).astype(np.uint8)


def regions_to_brats_labels(regions: np.ndarray) -> np.ndarray:
    """Inverse of :func:`brats_labels_to_regions`: 3 masks -> one label map."""
    regions = np.asarray(regions).astype(bool)
    core, whole, enhancing = regions[0], regions[1], regions[2]
    label = np.zeros(core.shape, dtype=np.uint8)
    label[whole] = 2
    label[core] = 1
    label[enhancing] = 4
    return label
