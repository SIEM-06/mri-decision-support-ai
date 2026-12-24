"""From chosen raw series to the images of a case: runs src/prep and writes down what it did.

Only the prepared images (aligned, 1 mm, everything outside the brain exactly 0) leave the temporary folder. The
scan the preparation keeps for itself (native_reference, with the face on it) is deleted with that folder.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np

from backend.provenance import PREPARATION_LIBRARIES, library_versions
from src.brats.data import MODALITIES
from src.prep import pipeline, register, skullstrip
from src.prep.dicom import Series
from src.prep.pipeline import Prepared

# Names of the preparation's steps -> stages of a case.
STAGES = {"read": "import", "brain": "brain", "align": "align", "write": "prepare"}


class PreparationFailed(ValueError):
    """The scans cannot be analysed. ``preparation`` says how far it got; the message is shown to the user."""

    def __init__(self, message: str, preparation: dict | None = None):
        super().__init__(message)
        self.preparation = preparation


@dataclass
class RawScans:
    """What a new case is made from. ``discard`` deletes the temporary folder."""

    inputs: dict[str, Series | Path]
    folder: Path
    discard: Callable[[], None]


def settings(preparation: dict) -> dict:
    """How the images were made, for the case's provenance."""
    network = any(step["code"] == "brain" and "brain_cm3" in step for step in preparation["steps"])
    return {
        "settings": {
            "spacing_mm": pipeline.SPACING_MM, "margin_mm": pipeline.MARGIN_MM, "interpolation": "linear",
            "alignment": "rigid", "reference_role": preparation["reference_role"],
            "min_alignment_quality": register.MIN_QUALITY, "min_alignment_sharpness": register.MIN_SHARPNESS,
            "max_alignment_spread_mm": register.MAX_SPREAD_MM,
        },
        # None: the scans came without a skull, so the network did not run.
        "skullstrip_sha256": skullstrip.WEIGHTS_SHA256 if network else None,
        "libraries": library_versions(PREPARATION_LIBRARIES),
    }


def describe(prepared: Prepared, inputs: dict[str, Series | Path]) -> dict:
    """The ``preparation`` field of a case. Technical facts only: no name, no series description, no UID, no path."""
    quality = {step["role"]: step["quality"] for step in prepared.steps if step["code"] == "align"}
    roles = {}
    for role, grid in prepared.grids.items():
        sizes = [round(float(v), 3) for v in nib.affines.voxel_sizes(np.array(grid["affine"]))]
        source = inputs[role]
        roles[role] = {
            "registration_quality": quality.get(role),      # None: the scan the others were laid on
            "voxel_mm": sizes,
            "num_slices": source.num_slices if isinstance(source, Series) else int(grid["shape"][int(np.argmax(sizes))]),
        }
    return {
        "source": "dicom" if isinstance(next(iter(inputs.values())), Series) else "nifti",
        "reference_role": prepared.reference_role, "steps": prepared.steps, "warnings": prepared.warnings,
        "roles": roles, "native_grid": prepared.grids[prepared.reference_role], "transforms": prepared.transforms,
        "missing": [m for m in MODALITIES if m not in inputs],
    }


def prepare_raw(raw: RawScans, progress: Callable[[str, int, int], None]) -> tuple[dict[str, Path], dict | None]:
    """({sequence: prepared file in the temporary folder}, ``preparation`` or None when the input was ready as it is)."""
    prepared = pipeline.prepare(raw.inputs, raw.folder / "hazir",
                                lambda step, done, total: progress(STAGES[step], done, total))
    images = {role: Path(path) for role, path in prepared.images.items()}
    if prepared.unchanged:
        return images, None
    preparation = describe(prepared, raw.inputs)
    failed = [w["message"] for w in prepared.warnings if w["code"] == "registration_failed"]
    if failed:
        raise PreparationFailed("Çekimler üst üste getirilemediği için analiz yapılmadı. " + " ".join(failed)
                                + " Seri eşleştirmesini kontrol edip dosyaları yeniden yükle.", preparation)
    return images, preparation


def prepared_of(preparation: dict) -> Prepared:
    """Just enough of the original result for ``to_native``."""
    role = preparation["reference_role"]
    return Prepared(images={}, brain_mask=None, native_reference="", reference_role=role,
                    transforms=preparation["transforms"], grids={role: preparation["native_grid"]})
