"""Which measurements count for a case: the radiologist's correction if there is one, else the model's."""

from __future__ import annotations


def effective_analysis(case: dict) -> dict | None:
    return (case.get("correction") or {}).get("analysis") or case.get("analysis")


def effective_summary(case: dict) -> str | None:
    return (case.get("correction") or {}).get("summary") or case.get("summary")


def measurement_source(case: dict) -> str:
    """"corrected" (radiologist edited the mask) or "model"."""
    return "corrected" if (case.get("correction") or {}).get("analysis") else "model"
