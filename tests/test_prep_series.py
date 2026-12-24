"""Guessing FLAIR / T1 / T1ce / T2 from scan times and names."""

import pytest

from src.prep.dicom import Series
from src.prep.errors import PrepError
from src.prep.series import guess_roles, studies

FLAIR = dict(tr=9000.0, te=120.0, ti=2500.0)
T1 = dict(tr=1800.0, te=3.0, ti=900.0)
T2 = dict(tr=5000.0, te=100.0)
_count = 0


def make(description="", **fields):
    global _count
    _count += 1
    values = dict(key=f"s{_count}", description=description, rows=256, columns=256, pixel_spacing=(1.0, 1.0),
                  slice_spacing=3.0, study_date="20240101", number=_count, slices=tuple([None] * 50))
    return Series(**{**values, **fields})


def roles(*series):
    found = guess_roles(series)
    return {r: found[r].description if found[r] else None for r in ("flair", "t1", "t1ce", "t2")}


def test_complete_study_by_scan_times_alone():
    a, b, c, d = make(**FLAIR), make(**T1), make(**T1, contrast_agent=True), make(**T2)
    found = guess_roles([a, b, c, d])
    assert (found["flair"], found["t1"], found["t1ce"], found["t2"]) == (a, b, c, d)
    assert all(found["reasons"].values())


def test_contrast_in_a_flair_does_not_make_it_t1ce():
    assert roles(make("post flair", **FLAIR, contrast_agent=True)) == {
        "flair": "post flair", "t1": None, "t1ce": None, "t2": None}


@pytest.mark.parametrize("name, role", [
    ("AX T2 FLAIR", "flair"), ("t2_tirm_tra_dark-fluid", "flair"), ("Ax T1 FLAIR +C", "t1ce"), ("AX T2 PROPELLER", "t2"),
    ("t1_mprage_sag_p2_iso", None), ("T1W_TRA_KONTRASTLI", "t1ce"), ("T1 AKSİYEL KONTRASTSIZ", "t1"),
    ("T1 TRA POST CONTRAST", "t1ce"), ("T1 TRA PRECONTRAST", "t1"), ("AX T1 GD", "t1ce"), ("t1 tra ikm", "t1ce"),
    ("3D BRAVO C+", "t1ce"), ("SAG T1 without contrast", "t1"), ("AX T1 PRE-OP", None), ("t2_space_sag", "t2"),
    ("T1 kontrast sonrası", "t1ce"), ("T1 kontrast öncesi", "t1"), ("AX T1/T2 DUAL", None), ("AX T1 W/O", "t1"),
    ("T1 KM-", "t1"), ("T1 AX GD - SAG REF", "t1ce"), ("T1 KONTRASTLI DEGIL", "t1"), ("T1 KONTRAST YOK", "t1"),
    ("AX T1 W&WO", None), ("AX T1 non-contrast", "t1"), ("AX T1 POSTOP", None), ("AX T1 POSTOP GD", "t1ce"),
])
def test_names_alone(name, role):
    assert {r for r, d in roles(make(name)).items() if d} == ({role} if role else set())


@pytest.mark.parametrize("fields", [
    dict(description="ep2d_diff_b1000", tr=5000.0, te=90.0), dict(description="T2* GRE", tr=700.0, te=20.0),
    dict(description="SWI mIP"), dict(description="TOF 3D MRA", tr=22.0, te=4.0), dict(description="T2 STIR", tr=5000.0, te=80.0, ti=160.0),
    dict(description="AX T2", image_type=("DERIVED", "PRIMARY", "ADC")), dict(description="T1 POST SUB"),
    dict(description="AX T2", b_value=1000.0), dict(description="AX T2", scanning_sequence=("EP", "SE")),
    dict(description="SAG T2", body_part="CSPINE"), dict(description="AX T2", problem="bozuk"),
    dict(description="AX T1 POST", image_type=("ORIGINAL", "PRIMARY", "P", "ND")),
    dict(description="AX T2", **T1), dict(description="PD", tr=3000.0, te=15.0), dict(description="t2_ci3d_tra_iso"),
])
def test_not_guessed(fields):
    assert not any(roles(make(**fields)).values())


def test_a_flair_without_its_inversion_time_is_not_taken_for_a_t2():
    lost = dict(tr=9000.0, te=120.0)
    assert not any(roles(make("ax brain", **lost)).values())
    assert not any(roles(make("ax brain", tr=5000.0, te=100.0, scanning_sequence=("SE", "IR"))).values())
    assert roles(make("ax flair", **lost))["flair"] and roles(make("ax t2", **lost))["t2"]


def test_single_t1_without_contrast_information_stays_open():
    found = guess_roles([make("AX T1", **T1)])
    assert found["t1"] is None and found["t1ce"] is None and "kendin seç" in found["reasons"]["t1"]


def test_empty_contrast_field_means_no_contrast_only_when_used_elsewhere():
    assert roles(make("ax t1", **T1), make("flair", **FLAIR, contrast_agent=True))["t1"] == "ax t1"


def test_contradicting_contrast_information_stays_open():
    assert not any(roles(make("T1 PRE", **T1, contrast_agent=True)).values())


def test_best_of_several_is_thin_and_covers_the_head():
    thin_slab = make("t2 slab", **T2, slice_spacing=1.0, slices=tuple([None] * 40))
    thick, thin = make("t2 thick", **T2, slice_spacing=5.0, slices=tuple([None] * 30)), make("t2 thin", **T2)
    found = guess_roles([thin_slab, thick, thin])
    assert found["t2"] is thin and len(found["candidates"]["t2"]) == 3 and "3 aday" in found["reasons"]["t2"]


def test_visits_and_patients_are_never_mixed():
    a, b, c = make("AX T2"), make("AX T2", study_date="20240301"), make("AX T2", subject=1)
    assert list(studies([a, b, c])) == [(0, "20240101"), (0, "20240301"), (1, "20240101")]
    with pytest.raises(PrepError):
        guess_roles([a, b])
