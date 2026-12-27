"""Input quality checks run at upload.

These are *warnings*, not errors: the case is still analysed, but the
radiologist sees what is unusual about the input before trusting the mask.
Hard errors (unreadable file, not 3D, different shapes) stay in cases.py, which
also asks ``input_problem`` here for voxel values that cannot be analysed.

Each warning is a dict:
    {"code": "spacing", "level": "warn" | "strong", "message": "<plain Turkish>"}
"strong" means the result is likely wrong, not just less reliable.
"""

from __future__ import annotations

from itertools import combinations

import nibabel as nib
import numpy as np

from backend.scans import same_grid
from src.prep.pipeline import NO_ORIENTATION
from src.brats.orientation import to_lps

# What the model was trained on: BraTS volumes are 240×240×155, 1 mm isotropic,
# in LPS order. Other axis orders are turned into LPS before the model runs
# (src/brats/orientation.py), so they are no reason for a warning.
BRATS_SHAPE = (240, 240, 155)
# A voxel side further than this from 1 mm counts as "far from 1 mm isotropic".
SPACING_TOLERANCE_MM = 0.2
# Coefficient of variation (std / |mean|) below this means "nearly one value everywhere".
NEAR_CONSTANT_CV = 0.01

_LABELS = {"flair": "FLAIR", "t1": "T1", "t1ce": "T1ce", "t2": "T2"}


def _same_values(a: np.ndarray, b: np.ndarray) -> bool:
    return a.shape == b.shape and all(np.array_equal(x, y) for x, y in zip(a, b))


def _all_finite(data: np.ndarray) -> bool:
    if data.dtype.kind in "iub":          # whole numbers are always finite
        return True
    # The model works in float32: a value too large for it becomes infinite there.
    with np.errstate(over="ignore"):
        return all(np.isfinite(plane.astype(np.float32)).all() for plane in data)


def input_problem(arrays: dict[str, np.ndarray]) -> str | None:
    """Reason why these four sequences must not be analysed (Turkish, for the user), or None.

    ``arrays`` maps modality -> voxel values. Everything is read plane by plane
    and never copied as a whole, so it is cheap on memory.
    """
    # One NaN would spread over the whole normalised sequence and the mask would come out empty.
    broken = [_LABELS[m] for m, data in arrays.items() if not _all_finite(data)]
    if broken:
        return (f"{', '.join(broken)} dosyasında geçersiz (NaN ya da sonsuz) voksel değeri var. "
                "Dosyayı yeniden dışa aktarıp tekrar yükle.")
    for a, b in combinations(arrays, 2):
        if _same_values(arrays[a], arrays[b]):
            return (f"{_LABELS[a]} ve {_LABELS[b]} için aynı görüntü yüklenmiş. "
                    "Her sekans için kendi dosyasını seç.")
    return None


def sequence_facts(image: nib.Nifti1Image, data: np.ndarray) -> dict:
    """The few numbers about one uploaded sequence that the checks need.

    Computed while the file is open, so the image data is read only once.
    Mean and spread are summed plane by plane: a float64 copy of the whole
    volume would take four times the memory of the file.
    """
    data = np.asanyarray(data)
    mean = sum(float(plane.sum(dtype=np.float64)) for plane in data) / data.size
    std = (sum(float(np.square(plane - mean, dtype=np.float64).sum()) for plane in data) / data.size) ** 0.5
    low, high = float(data.min()), float(data.max())
    shape, affine = tuple(int(s) for s in data.shape), np.asarray(image.affine, dtype=np.float64)
    try:
        # Grid as the model will see it, so two files that only store the axes differently count as equal.
        lps, affine = to_lps(data, affine)       # a view, not a copy
        lps_shape = tuple(int(s) for s in lps.shape)
    except (ValueError, np.linalg.LinAlgError):
        lps_shape = shape                        # unusable affine: the analysis refuses it with a clear message
    return {
        "shape": shape,
        "lps_shape": lps_shape,
        "spacing": tuple(float(s) for s in image.header.get_zooms()[:3]),
        "affine": affine,
        "all_zero": low == high == 0.0,
        # low == high: one single value. Otherwise compare spread to the mean.
        "near_constant": low == high or std <= NEAR_CONSTANT_CV * abs(mean),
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


# Remarks of the preparation step after which the result is likely wrong, not just less reliable.
_STRONG_PREPARATION = {"partial_coverage", "dates_differ", "no_orientation"}


def orientation_warnings(modalities: list[str]) -> list[dict]:
    """For files that do not say how the head lies in them: the side would be a guess that looks like a finding."""
    if not modalities:
        return []
    return [{"code": "no_orientation", "level": "strong",
             "message": f"{', '.join(_LABELS[m] for m in modalities)}: {NO_ORIENTATION}"}]


def preparation_warnings(found: list[dict]) -> list[dict]:
    """The preparation step's own remarks ({code, message, role?}) as case warnings."""
    return [{"code": w["code"], "level": "strong" if w["code"] in _STRONG_PREPARATION else "warn",
             "message": w["message"], "source": "preparation"} for w in found]


def quality_warnings(facts: dict[str, dict], prepared_here: bool = False) -> list[dict]:
    """Turn per-sequence facts (modality -> sequence_facts) into a list of warnings.

    ``prepared_here``: the grid was made by our own preparation step, which cuts it to the brain on purpose. Then
    another size than BraTS says nothing about the input.
    """
    warnings: list[dict] = []

    def add(code: str, level: str, message: str) -> None:
        warnings.append({"code": code, "level": level, "message": message})

    # 1. Same voxel grid? Shapes are already equal (hard error otherwise), but the
    #    affines can still differ: then the four sequences do not overlap voxel by voxel.
    reference = next(iter(facts))
    differing = [m for m, f in facts.items()
                 if not same_grid(f["affine"], facts[reference]["affine"], f["lps_shape"])]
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
    if not prepared_here and facts[reference]["lps_shape"] != BRATS_SHAPE:
        add("shape", "warn",
            f"Hacim boyutu {' × '.join(map(str, shape))}; BraTS çekimleri 240 × 240 × 155. "
            "Girdi BraTS biçiminde hazırlanmamış olabilir.")

    # 4. Empty or flat sequence: almost certainly the wrong file.
    for modality, f in facts.items():
        if f["all_zero"]:
            add("empty", "strong", f"{_LABELS[modality]} hacmindeki bütün değerler sıfır. Yanlış dosya olabilir.")
        elif f["near_constant"]:
            add("constant", "strong",
                f"{_LABELS[modality]} hacmi neredeyse tek bir değerden oluşuyor. Yanlış ya da bozuk dosya olabilir.")
    return warnings
