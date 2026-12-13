"""Input quality checks run at upload.

These are *warnings*, not errors: the case is still analysed, but the
radiologist sees what is unusual about the input before trusting the mask.
Hard errors (unreadable file, not 3D, different shapes) stay in cases.py.

Each warning is a dict:
    {"code": "spacing", "level": "warn" | "strong", "message": "<plain Turkish>"}
"strong" means the result is likely wrong, not just less reliable.
"""

from __future__ import annotations

import nibabel as nib
import numpy as np

# What the model was trained on: BraTS volumes are 240×240×155, 1 mm isotropic,
# stored in LPS orientation (index grows toward patient Left, Posterior, Superior).
BRATS_SHAPE = (240, 240, 155)
BRATS_AXCODES = ("L", "P", "S")
# A voxel side further than this from 1 mm counts as "far from 1 mm isotropic".
SPACING_TOLERANCE_MM = 0.2
# Two affines closer than this (mm, element-wise) are treated as the same grid.
AFFINE_TOLERANCE = 1e-3
# Coefficient of variation (std / |mean|) below this means "nearly one value everywhere".
NEAR_CONSTANT_CV = 0.01

_LABELS = {"flair": "FLAIR", "t1": "T1", "t1ce": "T1ce", "t2": "T2"}


def sequence_facts(image: nib.Nifti1Image, data: np.ndarray) -> dict:
    """The few numbers about one uploaded sequence that the checks need.

    Computed while the file is open, so the image data is read only once.
    """
    data = np.asarray(data, dtype=np.float64)
    mean = float(data.mean())
    std = float(data.std())
    return {
        "shape": tuple(int(s) for s in data.shape),
        "spacing": tuple(float(s) for s in image.header.get_zooms()[:3]),
        "axcodes": tuple(nib.aff2axcodes(image.affine)),
        "affine": np.asarray(image.affine, dtype=np.float64),
        "all_zero": not data.any(),
        # ptp == 0: one single value. Otherwise compare spread to the mean.
        "near_constant": float(np.ptp(data)) == 0.0 or std <= NEAR_CONSTANT_CV * abs(mean),
    }


def _mm(values: tuple[float, ...]) -> str:
    """(0.9375, 0.9375, 5.0) -> "0,94 × 0,94 × 5" (Turkish decimal comma)."""
    return " × ".join(f"{round(v, 2):g}".replace(".", ",") for v in values)


def _group(facts: dict[str, dict], key: str) -> dict:
    """Group sequences that share a value: {value: "FLAIR, T1"}. Avoids four copies of one warning."""
    groups: dict = {}
    for modality, f in facts.items():
        groups.setdefault(f[key], []).append(_LABELS[modality])
    return {value: ", ".join(names) for value, names in groups.items()}


def quality_warnings(facts: dict[str, dict]) -> list[dict]:
    """Turn per-sequence facts (modality -> sequence_facts) into a list of warnings."""
    warnings: list[dict] = []

    def add(code: str, level: str, message: str) -> None:
        warnings.append({"code": code, "level": level, "message": message})

    # 1. Same voxel grid? Shapes are already equal (hard error otherwise), but the
    #    affines can still differ: then the four sequences do not overlap voxel by voxel.
    reference = next(iter(facts))
    differing = [m for m, f in facts.items()
                 if not np.allclose(f["affine"], facts[reference]["affine"], atol=AFFINE_TOLERANCE)]
    if differing:
        names = ", ".join(_LABELS[m] for m in differing)
        add("affine_mismatch", "strong",
            f"{names} sekansının konum bilgisi (affine) {_LABELS[reference]} ile aynı değil. Boyutlar aynı "
            "olsa da sekanslar birbirine hizalanmamış olabilir. Model dört sekansı voksel voksel üst üste "
            "koyar; hizasız girdide çizilen maske yanlış olur.")

    # 2. Voxel size. Volumes use the real spacing, so they stay correct; the model's drawing may not.
    for spacing, names in _group(facts, "spacing").items():
        if any(abs(s - 1.0) > SPACING_TOLERANCE_MM for s in spacing):
            add("spacing", "warn",
                f"{names}: voksel boyutu {_mm(spacing)} mm; model 1 mm izotrop BraTS verisiyle eğitildi. "
                "Bu çözünürlükte çizim kalitesi düşebilir. Hacimler gerçek voksel boyutuyla hesaplanır.")

    # 3. Grid size different from BraTS (same for all four after the hard check).
    shape = facts[reference]["shape"]
    if shape != BRATS_SHAPE:
        add("shape", "warn",
            f"Hacim boyutu {' × '.join(map(str, shape))}; BraTS çekimleri 240 × 240 × 155. "
            "Girdi BraTS biçiminde hazırlanmamış olabilir.")

    # 4. Orientation. The model reads the array as stored (no reorientation), so a
    #    different axis order means it sees the head turned compared to training.
    for axcodes, names in _group(facts, "axcodes").items():
        if axcodes != BRATS_AXCODES:
            add("orientation", "warn",
                f"{names}: yönelim {''.join(axcodes)}; BraTS dosyaları LPS. Model görüntüyü yeniden "
                "yönlendirmeden okur; farklı yönelimde çizim kalitesi düşebilir.")

    # 5. Empty or flat sequence: almost certainly the wrong file.
    for modality, f in facts.items():
        if f["all_zero"]:
            add("empty", "strong", f"{_LABELS[modality]} hacmindeki bütün değerler sıfır. Yanlış dosya olabilir.")
        elif f["near_constant"]:
            add("constant", "strong",
                f"{_LABELS[modality]} hacmi neredeyse tek bir değerden oluşuyor. Yanlış ya da bozuk dosya olabilir.")
    return warnings
