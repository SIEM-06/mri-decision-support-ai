"""One finished case as a FHIR R4 (4.0.1) ``collection`` Bundle.

Codes: a coding is only given where it was looked up on the page of its owner; everything else is text.
    observation-category#imaging, v2-0074#RAD, v3-ActReason#HTEST   terminology.hl7.org
    MR (DICOM)                                                       hl7.org/fhir/R4/codesystem-dicom-dcim.html
    cm3, mm (UCUM)                                                   terminology.hl7.org/ValueSet-ucum-common.html
The whole-tumour, core and enhancing volumes have no code: a general "Volume" code on all three would let a receiver
mix them up. The report itself has none either, or it could pass for the radiologist's own MR report.

Privacy: the free-text fields of a case (name, patient label, review note) can hold a person's name, so they are left
out; the bundle only says that a note exists.
"""

from __future__ import annotations

import re
import uuid
from datetime import datetime
from html import escape

from backend import __version__
from backend.effective import effective_summary, measurement_source
from backend.interop.common import drawing_revision, is_demo_model, measured, model_sha256, review_state
from backend.report import DISCLAIMER, VERDICT_TEXT

FHIR_VERSION = "4.0.1"
# Fixed for ever: identifiers are derived from it, so the same case always gets the same ones.
_NAMESPACE = uuid.UUID("5b0f2c1e-7f43-4c57-9a35-6d2f0f6f8a11")
_CATEGORY = "http://terminology.hl7.org/CodeSystem/observation-category"
_SECTION = "http://terminology.hl7.org/CodeSystem/v2-0074"
_REASON = "http://terminology.hl7.org/CodeSystem/v3-ActReason"
_DICOM = "http://dicom.nema.org/resources/ontology/DCM"
_UCUM = "http://unitsofmeasure.org"
_UID = re.compile(r"(0|[1-9]\d*)(\.(0|[1-9]\d*))+")
_UNITS = {"cm3": "cm³", "mm": "mm"}
_REGIONS = {
    "WT": "Tüm tümör hacmi (ödem dahil)",
    "TC": "Tümör çekirdeği hacmi (nekroz + kontrast tutan)",
    "ET": "Kontrast tutan tümör hacmi",
}


def _uuid(*parts: str) -> str:
    return str(uuid.uuid5(_NAMESPACE, "/".join(parts)))


def _instant(value: str | None) -> str | None:
    """FHIR wants a time zone; case.json holds this computer's local time without one."""
    return datetime.fromisoformat(value).astimezone().isoformat(timespec="seconds") if value else None


def _quantity(value: float, unit: str) -> dict:
    # Three decimals: 0.001 cm³ is one voxel of 1 mm.
    return {"value": round(float(value), 3), "unit": _UNITS[unit], "system": _UCUM, "code": unit}


def _review_text(case: dict) -> str:
    """The verdict in one sentence; a verdict on an older drawing says so first."""
    state, review = review_state(case), case.get("review") or {}
    if state == "none":
        return "Radyolog değerlendirmesi: henüz değerlendirilmedi."
    verdict = VERDICT_TEXT.get(review.get("verdict"), "bilinmiyor")
    note = " Not yazılmış; kişisel bilgi içerebileceği için aktarılmadı." if review.get("note") else ""
    if state == "stale":
        return ("DİKKAT: Radyolog değerlendirmesi bu ölçümlerin dayandığı çizim için değildir. "
                f"Önceki çizim için verilen karar: {verdict}.{note}")
    return f"Radyolog değerlendirmesi: {verdict}.{note}"


class _Builder:
    def __init__(self, case: dict, patient_code: str | None, study_uid: str | None):
        self.case, self.analysis = case, measured(case)
        self.corrected = measurement_source(case) == "corrected"
        self.patient_code, self.study_uid = patient_code, study_uid
        self.entries: list[dict] = []
        # HTEST is the standard's label for "not real production data".
        self.meta = {"security": [{"system": _REASON, "code": "HTEST", "display": "test health data"}]} \
            if case.get("sample") else None

    def _id(self, kind: str) -> str:
        return _uuid("case", self.case["id"], kind)

    def add(self, resource_type: str, resource_id: str, **fields) -> dict:
        """Append a resource and return a reference to it."""
        resource = {"resourceType": resource_type, "id": resource_id}
        if self.meta:
            resource["meta"] = self.meta
        resource |= {key: value for key, value in fields.items() if value not in (None, [], "")}
        self.entries.append({"fullUrl": f"urn:uuid:{resource_id}", "resource": resource})
        return {"reference": f"urn:uuid:{resource_id}"}

    @staticmethod
    def _identifier(resource_id: str) -> list[dict]:
        return [{"system": "urn:ietf:rfc:3986", "value": f"urn:uuid:{resource_id}"}]

    def patient(self) -> dict:
        # Without a code the pseudonym comes from the case, not from the patient label: the label may be a name,
        # and a plain digest of a name can be guessed back.
        resource_id = _uuid("patient", self.patient_code) if self.patient_code else self._id("patient")
        identifier = [{"value": self.patient_code}] if self.patient_code else self._identifier(resource_id)
        return self.add("Patient", resource_id, identifier=identifier)

    def imaging_study(self, patient: dict) -> dict:
        resource_id = self._id("study")
        identifier = self._identifier(resource_id)
        if self.study_uid:
            identifier.insert(0, {"system": "urn:dicom:uid", "value": f"urn:oid:{self.study_uid}"})
        return self.add(
            "ImagingStudy", resource_id, identifier=identifier,
            status="unknown",       # whether the images are still in the hospital's archive is not known here
            modality=[{"system": _DICOM, "code": "MR", "display": "Magnetic Resonance"}],
            subject=patient, started=self.case.get("study_date"), description="Beyin MR",
        )

    def device(self) -> dict:
        case, sha256 = self.case, model_sha256(self.case)
        provenance = case.get("provenance") or {}
        versions = [("Model ağırlıklarının SHA-256 özeti", sha256),
                    ("NeuraScan sürümü (analiz)", provenance.get("app_version")),
                    ("Kaynak kod (git)", provenance.get("git_commit")),
                    ("NeuraScan sürümü (dışa aktarma)", __version__)]
        # The same weights and program are the same device in every bundle. Unknown weights are not: they get their own.
        key = "/".join(str(value) for _, value in versions) if sha256 else case["id"]
        return self.add(
            "Device", _uuid("device", key), status="active",
            deviceName=[{"name": "NeuraScan", "type": "user-friendly-name"}],
            type={"text": "Beyin tümörü bölütleme ve ölçüm yazılımı (araştırma amaçlı, tıbbi cihaz değildir)"},
            version=[{"type": {"text": text}, "value": value} for text, value in versions if value],
            note=[{"text": "DEMO model: sahte veriyle eğitilmiştir, sonuçların tıbbi anlamı yoktur."}]
            if is_demo_model(case) else None,
        )

    def observations(self, common: dict) -> list[dict]:
        analysis = self.analysis
        source = (f"Çizim: radyolog düzeltmesi (sürüm {drawing_revision(self.case)})." if self.corrected
                  else "Çizim: modelin kendi çizimi, elle düzeltilmedi.")
        common = common | {
            # "partial" is a status of reports only. For one measurement R4 defines "preliminary" as "initial or interim:
            # data may be incomplete or unverified".
            "status": "preliminary",
            "category": [{"coding": [{"system": _CATEGORY, "code": "imaging", "display": "Imaging"}]}],
        }
        measurement = common | {
            "device": self.device_reference,
            "method": {"text": "Bölütleme maskesinden hesap; maske: "
                               + ("model, ardından radyolog düzeltmesi" if self.corrected else "model")},
            "note": [{"text": source}],
        }

        def observe(kind: str, text: str, **value) -> dict:
            resource_id = self._id(kind)
            return self.add("Observation", resource_id, identifier=self._identifier(resource_id),
                            code={"text": text}, **((common if kind == "review" else measurement) | value))

        found = [observe(f"volume-{region}", text, valueQuantity=_quantity(analysis["volumes_cm3"][region], "cm3"))
                 for region, text in _REGIONS.items()]
        for kind, text, diameters in (
            ("diameters", "En büyük odağın en geniş aksiyel kesitteki çapları (ödem dahil)", analysis.get("diameters_mm")),
            ("et-diameters", "En büyük kontrast tutan parçanın en geniş aksiyel kesitteki çapları (RANO "
                             "değerlendirmesi değildir)", analysis.get("et_diameters_mm")),
        ):
            if diameters:
                found.append(observe(kind, text, component=[
                    {"code": {"text": name}, "valueQuantity": _quantity(diameters[key], "mm")}
                    for key, name in (("long", "Uzun çap"), ("short", "Uzun çapa dik kısa çap"))]))
        if "lesions" in analysis:       # absent in cases from the first version
            found.append(observe("foci", "Ayrı odak sayısı (en az 0,1 cm³)", valueInteger=len(analysis["lesions"])))

        review = self.case.get("review")
        if review:
            found.append(observe(
                "review", "Radyologun çizim hakkındaki kararı", valueString=_review_text(self.case),
                issued=_instant(review.get("saved_at")),
                component=[
                    {"code": {"text": "Karar şu anki çizim için mi"}, "valueBoolean": review_state(self.case) == "current"},
                    {"code": {"text": "Kararın verildiği çizim (0: model, n: n. düzeltme)"},
                     "valueInteger": review.get("correction_revision", 0)},
                    {"code": {"text": "Şu anki çizim (0: model, n: n. düzeltme)"},
                     "valueInteger": drawing_revision(self.case)},
                ],
            ))
        return found

    def conclusion(self) -> list[str]:
        case = self.case
        lines = []
        if case.get("sample"):
            lines.append("ÖRNEK VERİ: gerçek bir hasta kaydı değildir. " + (case.get("sample_note") or ""))
        if is_demo_model(case):
            lines.append("DEMO MODEL: sahte veriyle eğitilmiş deneme modelidir, sonucun tıbbi anlamı yoktur.")
        lines.append("İMZASIZ PROGRAM ÇIKTISI. " + DISCLAIMER)
        lines.append(effective_summary(case) or "")
        lines.append(_review_text(case))
        lines += [f"Uyarı: {w['message']}" for w in case.get("warnings") or [] if w.get("message")]
        return [line.strip() for line in lines if line.strip()]

    def bundle(self) -> dict:
        case = self.case
        patient = self.patient()
        study = self.imaging_study(patient)
        self.device_reference = self.device()
        made_at = _instant((case["correction"] if self.corrected else case).get(
            "saved_at" if self.corrected else "finished_at"))
        when = {"subject": patient, "effectiveDateTime": case.get("study_date"), "issued": made_at}
        observations = self.observations(when | {"derivedFrom": [study]})
        lines = self.conclusion()
        report_id = self._id("report")
        self.add(
            "DiagnosticReport", report_id, language="tr", identifier=self._identifier(report_id),
            text={"status": "generated", "div": '<div xmlns="http://www.w3.org/1999/xhtml">'
                  + "".join(f"<p>{escape(line)}</p>" for line in lines) + "</div>"},
            # Never "final": signing happens in the hospital's own system.
            status="partial",
            category=[{"coding": [{"system": _SECTION, "code": "RAD", "display": "Radiology"}]}],
            code={"text": "Beyin MR: yazılımla tümör ölçümü (radyoloji raporu değildir)"},
            **when, imagingStudy=[study], result=observations, conclusion="\n".join(lines),
        )
        bundle_id = self._id("bundle")
        return {
            "resourceType": "Bundle", "id": bundle_id, **({"meta": self.meta} if self.meta else {}),
            "identifier": self._identifier(bundle_id)[0], "type": "collection",
            "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"), "entry": self.entries,
        }


def bundle(case: dict, *, patient_code: str | None = None, study_uid: str | None = None) -> dict:
    """The case as a FHIR R4 Bundle (a plain dict, ready for json.dumps).

    Every resource keeps its id when the case is exported again, also after a correction, so a receiver can replace
    the old version. Only ``Bundle.timestamp`` depends on when this is called, and only the Device on the program version.

    Args:
        patient_code: the hospital's own pseudonym for this patient, if the user chose to send one. Never pass a name.
            Without it the Patient is anonymous and different for every case.
        study_uid: DICOM Study Instance UID, if the user wants the receiver to find the images. It points to the
            patient in the hospital's archive, so it is left out by default.
    """
    if study_uid is not None and (len(study_uid) > 64 or not _UID.fullmatch(study_uid)):
        raise ValueError("study_uid is not a DICOM UID")
    return _Builder(case, (patient_code or "").strip() or None, study_uid).bundle()
