"""How much "change" does the model invent in a tumour that did not change?

    python -m src.change.calibrate --data data/BraTS2020 --checkpoint best_model.pt --split split.json --out calibration.json

Every patient is "scanned again": the same head turned and shifted, with other brightness, uneven
illumination and noise. The model segments both, and the change map should find nothing. What it does find is divided
by the surface of the tumour: the thickness (mm) of the shell in which the two masks disagree. ``EDGE_MM`` in
change.py must cover this. Repeat it for every new model; the numbers in docs/DEGISIM_HARITASI.md are the v2 and v3 models'.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from collections.abc import Callable
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.affines import apply_affine
from scipy import ndimage

from src.brats.data import MODALITIES, find_cases, load_split, select_cases
from src.change.change import EDGE_MM, ORDER, Study, change_map
from src.change.register import resample

MAX_TURN_DEG, MAX_SHIFT_MM = 15.0, 12.0
BRIGHTNESS = (0.75, 1.3)        # exponent on the grey values
UNEVEN = 0.2                    # the illumination varies by at most this share
NOISE = 0.02                    # share of the brightest tissue

Segment = Callable[[list[str], Path], None]       # (flair, t1, t1ce, t2 paths; where to write the mask)


def random_pose(centre: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """4x4 matrix that turns a head around ``centre`` (mm) and shifts it."""
    axis = rng.normal(size=3)
    x, y, z = axis / np.linalg.norm(axis)
    shift = rng.normal(size=3)
    shift *= rng.uniform(0.25, 1.0) * MAX_SHIFT_MM / np.linalg.norm(shift)
    angle = np.deg2rad(rng.uniform(0.2, 1.0) * MAX_TURN_DEG)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    matrix = np.eye(4)
    matrix[:3, :3] += np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross
    matrix[:3, 3] = centre - matrix[:3, :3] @ centre + shift
    return matrix


def second_visit(image: np.ndarray, affine: np.ndarray, pose: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The same skull-stripped scan taken again. ``pose``: mm in the new scan -> mm in the given one."""
    brain = image > 0
    field = ndimage.zoom(rng.uniform(1 - UNEVEN, 1 + UNEVEN, (4, 4, 4)), np.array(image.shape) / 4.0, order=3)
    grey = (np.clip(image, 0, None) / np.percentile(image[brain], 99)) ** rng.uniform(*BRIGHTNESS) * field
    grey = np.where(brain, np.clip(grey + rng.normal(0, NOISE, image.shape), 1e-3, None), 0)
    moved = resample(grey, affine, pose, image.shape, affine)
    inside = resample(brain, affine, pose, image.shape, affine) >= 0.5
    return np.where(inside, moved, 0).astype(np.float32)


def measure(cases: list[dict], segment: Segment, work_dir: str | Path, seed: int = 0) -> dict:
    """Run the no-change test. Returns per region the shell thickness (mm) of every case, plus the raw volumes."""
    rows = []
    for number, case in enumerate(cases):
        rng = np.random.default_rng([seed, number])
        folder = Path(work_dir) / case["case_id"]
        folder.mkdir(parents=True, exist_ok=True)
        first = nib.load(case["image"][0])
        brain = np.asarray(first.dataobj) > 0
        pose = random_pose(apply_affine(first.affine, ndimage.center_of_mass(brain)), rng)
        again = []
        for modality, path in zip(MODALITIES, case["image"]):
            source = nib.load(path)
            data = second_visit(np.asarray(source.dataobj, dtype=np.float32), source.affine, pose, rng)
            again.append(str(folder / f"again_{modality}.nii.gz"))
            nib.save(nib.Nifti1Image(data, source.affine), again[-1])
        masks = folder / "mask.nii.gz", folder / "again_mask.nii.gz"
        segment(list(case["image"]), masks[0])
        segment(again, masks[1])

        reference = MODALITIES.index("t1ce")
        result = change_map(Study(again[reference], masks[1]), Study(case["image"][reference], masks[0]), folder / "change")
        row = {"case_id": case["case_id"], "registration": result["registration"], "regions": result["regions"],
               "new_foci": len(result["new_foci"])}
        if result["regions"]:
            row["shell_mm"] = {
                name: max(r["grown_cm3"], r["shrunk_cm3"]) / result["boundary_uncertainty_cm3"][name] * EDGE_MM[name]
                for name, r in result["regions"].items() if result["boundary_uncertainty_cm3"][name] > 0}
        rows.append(row)

    summary = {}
    for name in ORDER:
        shells = sorted(row["shell_mm"][name] for row in rows if name in row.get("shell_mm", {}))
        summary[name] = {"n": len(shells), "shell_mm": shells, "limit_mm": EDGE_MM[name],
                         "above_limit": sum(bool(s > EDGE_MM[name]) for s in shells)}
    return {"seed": seed, "not_aligned": sum(not row["registration"]["ok"] for row in rows),
            "with_false_new_foci": sum(row["new_foci"] > 0 for row in rows), "summary": summary, "cases": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="BraTS folder")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", help="split.json; only its test patients are used")
    parser.add_argument("--max-cases", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True, help="JSON file to write")
    args = parser.parse_args()

    from src.brats.predict import predict_case      # torch is slow to import; not needed for --help

    cases = find_cases(args.data)
    if args.split:
        cases = select_cases(cases, load_split(args.split)["test"])
    with tempfile.TemporaryDirectory() as work:
        result = measure(cases[: args.max_cases], lambda images, out: predict_case(args.checkpoint, images, out), work, args.seed)
    Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    for name, s in result["summary"].items():
        print(f"{name}: {s['above_limit']} of {s['n']} unchanged tumours above the {s['limit_mm']} mm limit; "
              f"shells (mm): {', '.join(f'{v:.2f}' for v in s['shell_mm'])}")


if __name__ == "__main__":
    main()
