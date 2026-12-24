"""Read-only views over stored cases: one patient's timeline, and one case as a JSON file."""

from __future__ import annotations

from backend import __version__
from backend.cases import now
from backend.effective import effective_analysis, effective_summary, measurement_source

EXPORT_NOTE = ("Araştırma amaçlı otomatik ölçüm. Tanı değildir; sorumlu hekimin değerlendirmesinin yerini tutmaz.")


def timeline(cases: list[dict], patient: str) -> dict:
    """All finished studies with this patient label: dated ones oldest first, the others listed separately."""
    patient = patient.strip()
    mine = [c for c in cases if patient and c["patient"] == patient and c["status"] == "done"]
    dated = sorted((c for c in mine if c["study_date"]), key=lambda c: (c["study_date"], c["created_at"]))
    return {
        "patient": patient,
        "studies": [{
            "id": c["id"], "name": c["name"], "study_date": c["study_date"],
            "volumes_cm3": effective_analysis(c)["volumes_cm3"],
            "source": measurement_source(c),
            "model_sha256": (c["provenance"] or {}).get("model_sha256"),
            "warnings": c["warnings"], "sample": c["sample"],
        } for c in dated],
        "undated": [{"id": c["id"], "name": c["name"]} for c in mine if not c["study_date"]],
    }


def export_case(case: dict) -> dict:
    """Measurements, where they came from, and the review. ``measurements`` is what the screen shows."""
    keys = ("id", "name", "patient", "study_date", "created_at", "finished_at", "shape", "sample", "sample_note",
            "warnings", "preparation", "provenance", "model", "stability", "review", "reviews", "correction")
    return {
        "app": "NeuraScan", "app_version": __version__, "exported_at": now(), "note": EXPORT_NOTE,
        "measurement_source": measurement_source(case),
        "measurements": effective_analysis(case), "summary": effective_summary(case),
        "model_measurements": case["analysis"],
        **{key: case.get(key) for key in keys},
    }
