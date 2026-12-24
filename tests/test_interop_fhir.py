"""FHIR export: right numbers, valid references, nothing private, valid FHIR.

Validated against fhir.resources' R4B (4.3.0) models, and against the official R4 (4.0) JSON schema when
NEURASCAN_R4_SCHEMA names a copy of fhir.schema.json and jsonschema is installed.
"""

import copy
import json
import os
import uuid

import numpy as np
import pytest

from backend.cases import new_case
from backend.interop import fhir
from backend.interop.common import InteropError
from src.brats.analysis import analyze_segmentation, summary_sentence

SHA = "ab" * 32
SECRET = "Ayşe Yılmaz"


def _labels(core=6):
    """A 20 x 20 x 20 box of oedema around a box of enhancing tissue around necrosis (1 mm voxels)."""
    labels = np.zeros((64, 64, 64), np.uint8)
    labels[10:30, 20:40, 20:40] = 2
    labels[15:15 + core, 25:35, 25:35] = 4
    labels[16:15 + core - 1, 28:32, 28:32] = 1
    return labels


def _measured(labels, source="model"):
    analysis = analyze_segmentation(labels, np.diag([-1.0, -1.0, 1.0, 1.0]))
    return analysis, summary_sentence(analysis, source)


def make_case(**fields):
    analysis, summary = _measured(_labels())
    return new_case("20260105-101010-abc123", SECRET, (64, 64, 64), **{
        "status": "done", "patient": SECRET, "study_date": "2026-01-05", "finished_at": "2026-01-05T10:12:00",
        "analysis": analysis, "summary": summary, "model": {"is_demo": False, "sha256": SHA},
        "provenance": {"model_sha256": SHA, "app_version": "2.0.0", "git_commit": None}, **fields})


def corrected(case, revision=1):
    analysis, summary = _measured(_labels(core=12), "corrected")
    return case | {"correction": {"saved_at": "2026-01-06T09:00:00", "revision": revision, "analysis": analysis,
                                  "summary": summary}}


def of_type(bundle, kind):
    return [e["resource"] for e in bundle["entry"] if e["resource"]["resourceType"] == kind]


def volumes(bundle):
    return [o["valueQuantity"]["value"] for o in of_type(bundle, "Observation") if "valueQuantity" in o]


REVIEW = {"verdict": "ok", "note": f"{SECRET} için uygundur", "saved_at": "2026-01-05T11:00:00", "correction_revision": 0}
NO_TUMOUR = dict(zip(("analysis", "summary"), _measured(np.zeros((8, 8, 8), np.uint8))))
CASES = {
    "plain": make_case(),
    "undated": make_case(study_date=None, provenance=None, model=None),
    "corrected, stale review": corrected(make_case(review=REVIEW)),
    "sample": make_case(sample=True, sample_note="ÖRNEK. <açık veri> & CC BY-SA"),
    "demo": make_case(model={"is_demo": True, "sha256": SHA}, warnings=[{"code": "x", "message": "Kesit kalın."}]),
    "no tumour": make_case(**NO_TUMOUR),
}


@pytest.mark.parametrize("name", CASES)
def test_is_valid_fhir(name):
    pytest.importorskip("fhir.resources")
    from fhir.resources import R4B
    from fhir.resources.R4B.bundle import Bundle

    assert R4B.__fhir_version__ == "4.3.0"      # the installed default is release 5, which is not what we write
    for options in ({}, {"patient_code": "HASTA-17", "study_uid": "1.2.840.99"}):
        text = json.dumps(fhir.bundle(CASES[name], **options))
        Bundle.model_validate_json(text)


@pytest.mark.parametrize("name", CASES)
def test_matches_the_official_r4_schema(name):
    path = os.environ.get("NEURASCAN_R4_SCHEMA")
    if not path:
        pytest.skip("NEURASCAN_R4_SCHEMA is not set")
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads(open(path, encoding="utf-8").read())
    assert schema["id"] == "http://hl7.org/fhir/json-schema/4.0"
    # Against each resource's own definition: the schema's top-level "oneOf" would only say "no match".
    for resource in [b := fhir.bundle(CASES[name], study_uid="1.2.3"), *(e["resource"] for e in b["entry"])]:
        one = {"$ref": f"#/definitions/{resource['resourceType']}", "definitions": schema["definitions"]}
        jsonschema.Draft6Validator(one).validate(resource)
    broken = copy.deepcopy(b) | {"type": "no such type"}
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.Draft6Validator(one | {"$ref": "#/definitions/Bundle"}).validate(broken)


def test_numbers_and_units_are_the_measured_ones():
    result = fhir.bundle(make_case())
    # Boxes counted by hand: 20³ voxels in all; core 6 x 10 x 10; necrosis 4 x 4 x 4 of it.
    assert volumes(result) == [8.0, 0.6, 0.536]
    assert {o["valueQuantity"]["code"] for o in of_type(result, "Observation") if "valueQuantity" in o} == {"cm3"}
    long, short = of_type(result, "Observation")[3]["component"]
    assert long["valueQuantity"]["value"] == pytest.approx(19 * 2**0.5, abs=1e-3)
    assert long["valueQuantity"]["code"] == short["valueQuantity"]["code"] == "mm"
    assert of_type(result, "ImagingStudy")[0]["started"] == "2026-01-05"
    assert SHA in [v["value"] for v in of_type(result, "Device")[0]["version"]]


def test_a_correction_replaces_the_numbers_but_not_the_identifiers():
    before, after = fhir.bundle(make_case()), fhir.bundle(corrected(make_case()))
    assert volumes(after) == [8.0, 1.2, 1.2 - 0.16]
    assert [e["fullUrl"] for e in before["entry"]] == [e["fullUrl"] for e in after["entry"]]
    assert "radyolog düzeltmesi (sürüm 1)" in json.dumps(of_type(after, "Observation"), ensure_ascii=False)
    assert "Radyolog düzeltmesi" not in of_type(before, "DiagnosticReport")[0]["conclusion"]


def test_a_stale_review_is_visible_and_nothing_is_ever_final():
    fresh = fhir.bundle(make_case(review=REVIEW))
    stale = fhir.bundle(corrected(make_case(review=REVIEW)))
    undone = fhir.bundle(make_case(review=REVIEW | {"correction_revision": 2}))
    for result, outdated in ((fresh, False), (stale, True), (undone, True)):
        report = of_type(result, "DiagnosticReport")[0]
        assert ("DİKKAT" in report["conclusion"]) is outdated
        assert ("DİKKAT" in report["text"]["div"]) is outdated
        assert of_type(result, "Observation")[-1]["component"][0]["valueBoolean"] is not outdated
        assert report["status"] == "partial"
        # Not "partial": R4's list for an Observation does not have it, and a server would refuse the whole bundle.
        assert {r["status"] for r in of_type(result, "Observation")} == {"preliminary"}
    assert "henüz değerlendirilmedi" in of_type(fhir.bundle(make_case()), "DiagnosticReport")[0]["conclusion"]


@pytest.mark.parametrize("name", CASES)
def test_references_and_identifiers(name):
    result = fhir.bundle(CASES[name])
    urls = [e["fullUrl"] for e in result["entry"]]
    assert len(set(urls)) == len(urls)
    for entry in result["entry"]:
        assert entry["fullUrl"] == f"urn:uuid:{entry['resource']['id']}"
        uuid.UUID(entry["resource"]["id"])

    def references(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "reference":
                    yield value
                else:
                    yield from references(value)
        elif isinstance(node, list):
            for value in node:
                yield from references(value)

    assert set(references(result)) <= set(urls)
    report = of_type(result, "DiagnosticReport")[0]
    assert len(report["result"]) == len(of_type(result, "Observation"))
    again = fhir.bundle(copy.deepcopy(CASES[name]))
    assert again["entry"] == result["entry"] and again["id"] == result["id"]


def test_no_name_from_any_free_text_field():
    text = json.dumps(fhir.bundle(corrected(make_case(review=REVIEW))), ensure_ascii=False)
    assert "Ayşe" not in text and "Yılmaz" not in text
    assert "Not yazılmış" in text


def test_patient_is_only_linked_with_an_explicit_code():
    other = make_case() | {"id": "20260405-101010-def456"}
    assert of_type(fhir.bundle(make_case()), "Patient")[0]["id"] != of_type(fhir.bundle(other), "Patient")[0]["id"]
    a, b = (of_type(fhir.bundle(c, patient_code="H-17"), "Patient")[0] for c in (make_case(), other))
    assert a == b and a["identifier"] == [{"value": "H-17"}]


def test_study_uid_only_on_request_and_checked():
    uid = {"system": "urn:dicom:uid", "value": "urn:oid:1.2.840.99"}
    assert uid not in of_type(fhir.bundle(make_case()), "ImagingStudy")[0]["identifier"]
    assert uid in of_type(fhir.bundle(make_case(), study_uid="1.2.840.99"), "ImagingStudy")[0]["identifier"]
    for bad in ("1.2.840.99\n", "01.2", "abc", "1." * 40 + "1"):
        with pytest.raises(ValueError):
            fhir.bundle(make_case(), study_uid=bad)


def test_sample_and_demo_are_marked():
    sample, plain, demo = (fhir.bundle(CASES[n]) for n in ("sample", "plain", "demo"))
    for resource in [sample, *(e["resource"] for e in sample["entry"])]:
        assert [s["code"] for s in resource["meta"]["security"]] == ["HTEST"]
    assert "HTEST" not in json.dumps(plain)
    assert of_type(sample, "DiagnosticReport")[0]["conclusion"].startswith("ÖRNEK VERİ")
    assert "&lt;açık veri&gt; &amp;" in of_type(sample, "DiagnosticReport")[0]["text"]["div"]
    assert "DEMO" in of_type(demo, "DiagnosticReport")[0]["conclusion"] and of_type(demo, "Device")[0]["note"]


def test_no_tumour_is_reported_as_zero():
    result = fhir.bundle(CASES["no tumour"])
    assert volumes(result) == [0.0, 0.0, 0.0]
    assert not any("çap" in o["code"]["text"] for o in of_type(result, "Observation"))


@pytest.mark.parametrize("status", ["queued", "running", "failed"])
def test_unfinished_cases_are_refused(status):
    with pytest.raises(InteropError):
        fhir.bundle(make_case(status=status, analysis=None))
