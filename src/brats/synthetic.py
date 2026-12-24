"""Generate a tiny *fake* BraTS-shaped dataset.

This is NOT medical data. It exists so the whole pipeline (train -> evaluate
-> predict) can be run in a minute on a CPU to check that the code works
before spending GPU hours on the real dataset.

    python -m src.brats.synthetic --out data/fake_brats --num-cases 12
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np

from src.brats.data import MODALITIES


def _sphere(shape: tuple[int, int, int], centre: np.ndarray, radius: float) -> np.ndarray:
    grid = np.stack(np.meshgrid(*[np.arange(s) for s in shape], indexing="ij"))
    dist = np.sqrt(((grid - centre.reshape(3, 1, 1, 1)) ** 2).sum(axis=0))
    return dist <= radius


def make_synthetic_dataset(
    out_dir: str | Path,
    num_cases: int = 12,
    shape: tuple[int, int, int] = (48, 48, 48),
    seed: int = 0,
) -> Path:
    """Write ``num_cases`` fake patients in the BraTS2020 folder layout."""
    out = Path(out_dir)
    rng = np.random.default_rng(seed)
    size = np.array(shape)
    # 1 mm voxels with flipped x/y axes and an offset, like real BraTS files.
    affine = np.diag([-1.0, -1.0, 1.0, 1.0])
    affine[:3, 3] = [0.0, 239.0, 0.0]

    for i in range(1, num_cases + 1):
        case_id = f"BraTS20_Training_{i:03d}"
        case_dir = out / case_id
        case_dir.mkdir(parents=True, exist_ok=True)

        brain = _sphere(shape, size / 2, radius=min(shape) * 0.45)
        centre = size / 2 + rng.uniform(-0.15, 0.15, size=3) * size
        r = min(shape) * rng.uniform(0.14, 0.22)

        # Nested like a real glioma: edema outside, core inside, enhancing centre.
        seg = np.zeros(shape, dtype=np.uint8)
        seg[_sphere(shape, centre, r) & brain] = 2
        seg[_sphere(shape, centre, r * 0.65) & brain] = 1
        seg[_sphere(shape, centre, r * 0.35) & brain] = 4

        # Each modality highlights different tissue, loosely mimicking real MRI.
        boost = {
            "flair": {2: 0.6, 1: 0.4, 4: 0.4},
            "t1": {2: -0.1, 1: -0.3, 4: -0.2},
            "t1ce": {2: 0.0, 1: 0.1, 4: 0.8},
            "t2": {2: 0.5, 1: 0.5, 4: 0.3},
        }
        for modality in MODALITIES:
            vol = rng.normal(0.5, 0.05, size=shape)
            for label, delta in boost[modality].items():
                vol[seg == label] += delta
            vol = np.clip(vol, 0.01, None) * 1000.0
            vol[~brain] = 0.0  # skull-stripped: outside the brain is exactly 0
            nib.save(
                nib.Nifti1Image(vol.astype(np.float32), affine),
                case_dir / f"{case_id}_{modality}.nii.gz",
            )
        nib.save(nib.Nifti1Image(seg, affine), case_dir / f"{case_id}_seg.nii.gz")
    return out


def make_synthetic_ucsf(
    out_dir: str | Path, num_cases: int = 6, shape: tuple[int, int, int] = (32, 32, 32), seed: int = 1,
) -> Path:
    """The same fake patients in the folder layout expected of UCSF-PDGM, to try ``external.py``.

    Every other patient gets an (invented) BraTS21 ID in ``UCSF-PDGM-metadata.csv``.
    """
    out = Path(out_dir)
    with tempfile.TemporaryDirectory() as tmp:
        make_synthetic_dataset(tmp, num_cases, shape, seed)
        lines = ["ID,Sex,BraTS21 ID"]
        for number, source in enumerate(sorted(Path(tmp).iterdir()), 1):
            folder = out / f"UCSF-PDGM-{number:04d}_nifti"
            folder.mkdir(parents=True, exist_ok=True)
            for old, new in {"flair": "FLAIR", "t1": "T1", "t1ce": "T1c", "t2": "T2", "seg": "tumor_segmentation"}.items():
                shutil.copy(source / f"{source.name}_{old}.nii.gz", folder / f"UCSF-PDGM-{number:04d}_{new}.nii.gz")
            lines.append(f"UCSF-PDGM-{number:03d},M,{'' if number % 2 else f'BraTS2021_{number:05d}'}")
        (out / "UCSF-PDGM-metadata.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="Output folder")
    parser.add_argument("--num-cases", type=int, default=12)
    parser.add_argument("--size", type=int, default=48, help="Edge length of each cubic volume")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    out = make_synthetic_dataset(args.out, args.num_cases, (args.size,) * 3, args.seed)
    print(f"Wrote {args.num_cases} fake cases to {out}")


if __name__ == "__main__":
    main()
