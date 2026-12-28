"""Turn the hand-corrected UTSW-Glioma masks into BraTS 2021 labels, and repair the ones that were blurred.

    python -m src.brats.utsw_masks --masks utsw_maskeler --clinical utsw.tsv --out results/v4_veri \
        --write utsw --images utsw

The masks carry codes the data set does not explain. What we found before any training
(docs/superpowers/specs/2026-12-27-v4-model-tasarim.md, Ek 2):

* 1 necrosis, 2 edema and non-enhancing tumour, 4 enhancing: BraTS 2021.
* 3 without 1 and 2: the whole tumour outside the enhancing part is one group, dark on T1c. It becomes 2.
* In 99 masks the labels were averaged while the mask was moved to another grid, as if they were brightnesses.
  Halfway between background (0) and edema (2) that gives 1, "necrosis"; between edema (2) and enhancing (4) it
  gives 3. The sign is a skin of code 1 around the whole tumour, which no real necrosis has.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

from src.brats.label_audit import COLUMNS, count_labels

log = logging.getLogger(__name__)

SOURCE = "UTSW-Glioma (elle düzeltilmiş)"
SKIN = 2            # voxels: how deep the false necrosis reached in the patients that have nothing else in code 1
BLURRED_FROM = 0.4  # share of the tumour surface in code 1; measured: at most 0.06 in intact masks, 0.47 or more in blurred
_CUBE = np.ones((2, 2, 2), dtype=bool)


def surface_share(mask: np.ndarray, code: int = 1) -> float:
    """Which share of the faces between tumour and background belongs to ``code``."""
    faces = total = 0
    for axis in range(3):
        a = np.moveaxis(mask, axis, 0)
        for inside, outside in ((a[1:], a[:-1]), (a[:-1], a[1:])):
            edge = inside[(outside == 0) & (inside > 0)]
            faces += int((edge == code).sum())
            total += edge.size
    return faces / total if total else 0.0


def repair(mask: np.ndarray) -> np.ndarray:
    """Give every voxel that may be an average the label of its trusted surroundings.

    Trusted: background, enhancing tumour (nothing averages up to 4), edema that is not a thin film, and necrosis
    deeper than ``SKIN`` that is not a thin film. The others go to the label with most trusted voxels around them;
    a label far from the averaged value counts less (a 3 is more likely to come from 4 than from 1).
    """
    labels = np.array([0, 1, 2, 4])
    depth = ndimage.distance_transform_edt(np.pad(mask > 0, 1))[1:-1, 1:-1, 1:-1]
    trusted = (mask == 0) | (mask == 4) | ndimage.binary_opening(mask == 2, _CUBE)
    trusted |= ndimage.binary_opening(mask == 1, _CUBE) & (depth > SKIN)
    votes = np.stack([
        ndimage.gaussian_filter(((mask == c) & trusted).astype(np.float32), 0.8, truncate=5)
        * np.exp(-2.0 * np.abs(mask - c), dtype=np.float32) for c in labels])
    result = np.where(trusted, mask, labels[votes.argmax(axis=0)])
    alone = votes.max(axis=0) <= 0
    if alone.any():
        nearest = ndimage.distance_transform_edt(~trusted, return_distances=False, return_indices=True)
        result[alone] = mask[tuple(nearest)][alone]
    return result


def to_brats(mask: np.ndarray) -> tuple[np.ndarray, str]:
    """(mask with labels 0, 1, 2, 4, what was done: ``as_is``, ``single_group`` or ``repaired``)."""
    codes = np.rint(np.asarray(mask)).astype(np.int16)
    strange = sorted(set(np.unique(codes).tolist()) - {0, 1, 2, 3, 4, 5})
    if strange:
        raise ValueError(f"Unknown codes {strange}.")
    codes[codes == 5] = 2                       # one or two stray voxels in 5 patients
    if not codes.any():
        raise ValueError("The mask is empty.")
    if surface_share(codes) > BLURRED_FROM:
        box = tuple(slice(max(int(i.min()) - 6, 0), int(i.max()) + 7) for i in np.nonzero(codes))
        codes[box] = repair(codes[box])
        return codes.astype(np.uint8), "repaired"
    if (codes == 3).any():
        if (codes == 1).any() or (codes == 2).any():
            raise ValueError("Code 3 next to 1 or 2 in a mask that was not blurred: meaning unknown.")
        codes[codes == 3] = 2
        return codes.astype(np.uint8), "single_group"
    return codes.astype(np.uint8), "as_is"


def read_grades(path: str | Path) -> dict[str, str]:
    """WHO grade per patient from the clinical table; ``?`` if it is not 2, 3 or 4."""
    with open(path, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    return {r["Subject ID"].strip(): g if (g := r["Tumor Grade"].strip()) in {"2", "3", "4"} else "?" for r in rows}


def _one(path: Path, grade: str, write: Path | None, images: Path | None) -> dict:
    case = path.name.split("_")[0]
    file = nib.load(path)
    mask, done = to_brats(np.asarray(file.dataobj))
    row = {"case_id": case, "collection": SOURCE, **count_labels(mask), "grade": grade, "mask": done}
    if images is not None:
        # The same check as for BraTS 2023: enhancing tumour must be brighter on T1c than the rest of the tumour.
        t1c = np.asarray(nib.load(images / case / f"{case}_t1ce.nii.gz").dataobj)
        rest = [float(np.median(t1c[mask == c])) for c in (1, 2) if (mask == c).sum() >= 50]
        enhancing = (mask == 4).sum() >= 50 and rest
        row["et_brightest"] = "" if not enhancing else int(np.median(t1c[mask == 4]) > max(rest))
    if write is not None:
        folder = write / case
        folder.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(mask, file.affine), folder / f"{case}_seg.nii.gz")
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--masks", required=True, help="folder with BTxxxx_rtumorseg_manual_correction.nii.gz")
    parser.add_argument("--clinical", required=True, help="the clinical table of the data set (.tsv)")
    parser.add_argument("--out", help="write utsw.csv and utsw_hastalar.json here")
    parser.add_argument("--write", help="write BTxxxx/BTxxxx_seg.nii.gz here")
    parser.add_argument("--images", help="folder with BTxxxx/BTxxxx_t1ce.nii.gz, to check the brightness of ET")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    files = sorted(Path(args.masks).glob("*_rtumorseg_manual_correction.nii.gz"))
    if not files:
        parser.error(f"No hand-corrected masks in {args.masks}")
    grades = read_grades(args.clinical)
    work = partial(_one, write=Path(args.write) if args.write else None, images=Path(args.images) if args.images else None)
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(work, files, [grades[f.name.split("_")[0]] for f in files], chunksize=4))
    log.info("%d masks: %s", len(rows), {k: sum(r["mask"] == k for r in rows) for k in ("as_is", "single_group", "repaired")})
    if args.out:
        out = Path(args.out)
        with open(out / "utsw.csv", "w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, [*COLUMNS, *(k for k in rows[0] if k not in COLUMNS)], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        people = [{"case_id": r["case_id"], "grade": r["grade"], "testable": r["mask"] != "repaired"} for r in rows]
        (out / "utsw_hastalar.json").write_text(json.dumps(people, indent=0) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
