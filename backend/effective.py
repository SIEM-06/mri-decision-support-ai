"""Which measurements count for a case: the radiologist's correction if there is one, else the model's."""

from __future__ import annotations

import re

# "seg_corrected-3.nii.gz" belongs to revision 3. The plain name is from before every revision had its own file.
CORRECTED_MASK = "seg_corrected.nii.gz"
_CORRECTED_NAME = re.compile(r"seg_corrected-\d+\.nii\.gz")


def corrected_mask_file(case: dict) -> str:
    """File name of the corrected mask that the saved numbers were measured on."""
    name = (case.get("correction") or {}).get("file")
    return name if isinstance(name, str) and _CORRECTED_NAME.fullmatch(name) else CORRECTED_MASK


def effective_analysis(case: dict) -> dict | None:
    return (case.get("correction") or {}).get("analysis") or case.get("analysis")


def effective_summary(case: dict) -> str | None:
    return (case.get("correction") or {}).get("summary") or case.get("summary")


def measurement_source(case: dict) -> str:
    """"corrected" (radiologist edited the mask) or "model"."""
    return "corrected" if (case.get("correction") or {}).get("analysis") else "model"
