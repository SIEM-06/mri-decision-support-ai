"""What the three formats share: which measurements count, who judged them, and which model drew them."""

from __future__ import annotations

from backend.effective import effective_analysis, measurement_source


class InteropError(ValueError):
    """The export cannot be made; the message is shown to the user and never holds patient data."""


def measured(case: dict) -> dict:
    """The measurements that count (the radiologist's correction if there is one), or InteropError."""
    analysis = effective_analysis(case)
    if case.get("status") != "done" or not analysis:
        raise InteropError("Yalnızca analizi tamamlanmış vakalar dışa aktarılabilir.")
    return analysis


def drawing_revision(case: dict) -> int:
    """0 = the model's own mask, n = correction n (the numbering set_review uses)."""
    return (case.get("correction") or {}).get("revision", 0) if measurement_source(case) == "corrected" else 0


def review_state(case: dict) -> str:
    """"none", "current", or "stale": the verdict was given for another drawing than the one exported."""
    review = case.get("review")
    if not review:
        return "none"
    return "current" if review.get("correction_revision", 0) == drawing_revision(case) else "stale"


def model_sha256(case: dict) -> str | None:
    """Digest of the weights that drew the mask, as recorded with the run."""
    return (case.get("provenance") or {}).get("model_sha256") or (case.get("model") or {}).get("sha256")


def is_demo_model(case: dict) -> bool:
    return bool((case.get("model") or {}).get("is_demo"))


def tissue_volumes(analysis: dict) -> dict[int, float]:
    """cm³ per mask label (1 necrotic core, 2 oedema, 4 enhancing) from the nested regions WT ⊃ TC ⊃ ET."""
    v = analysis["volumes_cm3"]
    # max(): two equal sums can differ in the last digit, and a volume is never negative.
    return {1: max(v["TC"] - v["ET"], 0.0), 2: max(v["WT"] - v["TC"], 0.0), 4: v["ET"]}
