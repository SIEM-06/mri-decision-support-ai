"""Tests for the PDF report of a 3D case (backend/report.py)."""

import json

import numpy as np
import pytest

nib = pytest.importorskip("nibabel")
from backend import report as pdf_report  # noqa: E402
from backend.compare import compare_cases  # noqa: E402

AFFINE = np.diag([1.0, 1.0, 1.0, 1.0])
SHAPE = (60, 72, 40)


def _write_study(folder, side="left", mask="seg", affine=AFFINE, shape=SHAPE):
    """Four sequences with a bright "brain" box, and a mask whose largest slice is index 20."""
    folder.mkdir(parents=True, exist_ok=True)
    volume = np.zeros(shape, dtype=np.float32)
    volume[8:-8, 6:-6, 4:-4] = np.random.default_rng(0).uniform(200, 400, volume[8:-8, 6:-6, 4:-4].shape)
    for name in ("flair", "t1", "t1ce", "t2"):
        nib.save(nib.Nifti1Image(volume, affine), folder / f"{name}.nii.gz")
    labels = np.zeros(shape, dtype=np.uint8)
    x = 14 if side == "left" else 36            # RAS: low index is the patient's left
    labels[x:x + 10, 30:44, 16:25] = 2
    labels[x + 2:x + 8, 33:41, 18:23] = 4
    labels[x + 4:x + 6, 35:38, 20] = 1
    nib.save(nib.Nifti1Image(labels, affine), folder / f"{mask}.nii.gz")
    return labels


def _analysis(wt=12.3, **extra):
    return {"has_tumor": True, "volumes_cm3": {"WT": wt, "TC": 5.0, "ET": 0.02}, "side": "left",
            "crosses_midline": False, "key_voxel": [18, 36, 20], "key_mm": [18.0, 36.0, 20.0],
            "diameters_mm": {"long": 40.0, "short": 30.0, "slice_index": 20, "num_slices": 40}} | extra


def _old_case(case_id="vaka-1", **extra):
    """A case as version 1 stored it: none of the v2 fields."""
    return {"id": case_id, "name": "Kontrol", "status": "done", "patient": "Hasta 7", "study_date": "2026-02-21",
            "warnings": [], "analysis": _analysis(), "summary": "Sol hemisferde kitle.", "review": None,
            "model": {"name": "best_model.pt", "is_demo": False}} | extra


def _lesion(wt):
    return {"index": 1, "volumes_cm3": {"WT": wt, "TC": 1.0, "ET": 0.5}, "side": "right", "crosses_midline": True,
            "diameters_mm": {"long": 20.0, "short": 10.0, "slice_index": 9, "num_slices": 40},
            "et_diameters_mm": None}


def _full_case(**extra):
    """A case with every v2 field of the contract."""
    enhancing = {"long": 22.0, "short": 9.0, "product_mm2": 198.0, "slice_index": 11, "num_slices": 40,
                 "measurable": False}
    v2 = {"et_diameters_mm": enhancing, "lesions": [_lesion(8.0), _lesion(4.0)], "bilateral": False,
          "specks": {"count": 3, "volume_cm3": 0.12}}
    region = {"mean": 0.91, "ci95": [0.9, 0.92], "median": 0.92, "below_half": 6, "zero": 0,
              "hd95_median": 3.6, "hd95_undefined": 3}
    return _old_case(
        analysis=_analysis(**v2), sample=True, sample_note="Açık veri örneği.",
        correction={"saved_at": "2026-12-21T23:05:00", "revision": 2, "summary": "Düzeltilmiş özet.",
                    "analysis": _analysis(10.0, **v2), "dice_vs_model": {"WT": 0.85, "TC": 1.0, "ET": 1.0},
                    "changed_cm3": 2.3},
        stability={"status": "done", "views": 4, "disagree_cm3": 1.1,
                   "volumes_cm3": {r: {"min": 11.0, "max": 13.0} for r in ("WT", "TC", "ET")}},
        provenance={"model_sha256": "ab" * 32, "app_version": "2.0.0", "git_commit": "0e54ccd0123",
                    "input_sha256": {"flair": "cd" * 32}},
        review={"verdict": "partial", "note": "Arka sınır geniş.", "saved_at": "2026-12-21T22:00:00"},
    ) | {"model": {"name": "best_model.pt", "test_stats": {"n": 55, "regions": {r: region for r in ("WT", "TC", "ET")}}}} | extra


@pytest.fixture
def printed(monkeypatch):
    """Everything written on the real pages as (page, right edge of the box, text).

    Text inside a PDF is compressed and font-encoded, so it is recorded on its way in.
    """
    seen = []
    real_cell, real_multi = pdf_report._Report.cell, pdf_report._Report.multi_cell

    def cell(self, w=None, h=None, text="", *args, **kwargs):
        if not self.measuring and text:
            # A one-line cell does not wrap: its text must fit the box it was given.
            assert self.get_string_width(text) <= (w or self.w - self.r_margin - self.x) + 0.05, text
            seen.append((self.page_no(), self.x + (w or 0), text))
        return real_cell(self, w, h, text, *args, **kwargs)

    def multi_cell(self, w, h=None, text="", *args, **kwargs):
        if not self.measuring and not kwargs.get("dry_run"):
            seen.append((self.page_no(), self.x + w, text))
        return real_multi(self, w, h, text, *args, **kwargs)

    monkeypatch.setattr(pdf_report._Report, "cell", cell)
    monkeypatch.setattr(pdf_report._Report, "multi_cell", multi_cell)
    return seen


def _all_text(printed):
    assert all(right <= 210 - pdf_report.MARGIN + 0.05 for _, right, _ in printed)
    return "\n".join(text for _, _, text in printed)


def test_unsupported_characters_become_a_visible_box():
    assert pdf_report.clean_text("王 Ağırbaşlı") == "□ Ağırbaşlı"
    assert pdf_report.clean_text("🧠") == "□"
    assert pdf_report.clean_text("s\u0327") == "ş"                 # letter + separate cedilla
    assert pdf_report.clean_text("a\tb\nc") == "a b\nc"


def test_old_case_builds_one_page_and_says_what_is_missing(tmp_path, printed):
    _write_study(tmp_path / "vaka-1")
    assert pdf_report.build_report(_old_case(), tmp_path / "vaka-1").startswith(b"%PDF")
    text = _all_text(printed)
    assert max(page for page, _, _ in printed) == 1
    assert "eski sürümle ölçüldü" in text and "Bu modelin test başarısı ölçülmemiştir." in text
    assert "ödem dahil" in text and "<0,1" in text                 # 0.02 cm³ is not zero
    assert "ÖRNEK VERİ" not in text and "Kararsızlık" not in text


def test_full_case_states_source_limits_and_fingerprints(tmp_path, printed):
    folder = tmp_path / "vaka-1"
    _write_study(folder)
    _write_study(folder, mask="seg_corrected")
    pdf_report.build_report(_full_case(), folder)
    text = _all_text(printed)
    for expected in ("ÖRNEK VERİ", "Düzeltilmiş özet.", "ELLE DÜZELTME", "sürüm 2, 21.12.2026 23:05",
                     "RANO değerlendirmesi değildir", "kısa çap <10 mm", "3 küçük parça", "Ayrı odaklar",
                     "Model kararsızlığı", "0,91 [0,90–0,92]", "6/55", "3/55", "bu hastanın güveni değildir",
                     "yalnızca glioma", "Sınırlar elle düzeltilmiştir.", "düzeltmeden önce yapıldı", "İmza",
                     "#ababababab", "FLAIR #cdcdcd", "FLAIR + çizim", "T1ce + çizim"):
        assert expected in text, expected
    pages = max(page for page, _, _ in printed)
    for page in range(1, pages + 1):
        footer = [t for p, _, t in printed if p == page]
        assert pdf_report.DISCLAIMER in footer and f"sayfa {page}/{pages}" in footer


def test_volume_table_uses_the_correction_and_keeps_the_model_beside_it():
    header, rows = pdf_report.volume_table(_full_case())
    assert header == ["Hacim (cm³)", "Düzeltilmiş", "Model (ilk çizim)", "Fark", "Dice", "Model kararsızlığı"]
    assert rows[0][1:] == ["10,0", "12,3", "−2,3", "0,85", "11,0 – 13,0"]
    assert pdf_report.volume_table(_old_case())[0] == ["Hacim (cm³)", "Model"]


def test_unverified_test_results_are_flagged_only_when_known_to_be_unverified():
    model = {"test_dice": {"WT": 0.9, "TC": 0.8, "ET": 0.7}, "test_cases": 55}
    assert not any("DOĞRULANMADI" in s for s in pdf_report.model_sentences(model))
    assert any("DOĞRULANMADI" in s for s in pdf_report.model_sentences(model | {"test_unverified": True}))


def test_result_from_another_hospital_is_stated_or_said_to_be_missing():
    model = {"test_dice": {"WT": 0.9, "TC": 0.8, "ET": 0.7}, "test_cases": 55}
    assert "Başka hastane verisiyle ölçülmüş bir sonucu yok." in pdf_report.model_sentences(model)
    external = {"cases": 7, "dice_mean": 0.5, "dice": {"WT": 0.61, "TC": 0.42, "ET": 0.47}}     # illustrative values
    text = " ".join(pdf_report.model_sentences(model | {"external": external}))
    assert "7 hastasında ortalama Dice: WT 0,61 · TC 0,42 · ET 0,47" in text and "klinik doğrulama değildir" in text


def test_no_tumour_report_does_not_claim_a_healthy_brain(tmp_path, printed):
    folder = tmp_path / "vaka-1"
    _write_study(folder)
    nib.save(nib.Nifti1Image(np.zeros(SHAPE, np.uint8), AFFINE), folder / "seg.nii.gz")
    analysis = {"has_tumor": False, "volumes_cm3": {"WT": 0.0, "TC": 0.0, "ET": 0.0}, "diameters_mm": None,
                "side": None, "crosses_midline": None, "lesions": [], "et_diameters_mm": None}
    pdf_report.build_report(_old_case(analysis=analysis, summary="İşaret yok."), folder)
    text = _all_text(printed)
    assert "tümör olmadığı anlamına gelmez" in text and "Orta aksiyel kesit 21/40" in text
    assert "+ çizim" not in text


def test_missing_corrected_mask_never_shows_the_models_outline(tmp_path):
    folder = tmp_path / "vaka-1"
    _write_study(folder)                                           # only seg.nii.gz exists
    assert pdf_report.load_key_slice(_full_case(), folder).labels is None


def test_long_note_flows_over_pages_without_losing_text(tmp_path, printed):
    _write_study(tmp_path / "vaka-1")
    words = [f"sözcük{i}" for i in range(240)]
    case = _old_case(name="Uzun " * 16, review={"verdict": "ok", "note": " ".join(words), "saved_at": None})
    pdf_report.build_report(case, tmp_path / "vaka-1")
    text = _all_text(printed)
    assert all(word in text.split() for word in words)


def test_key_slice_is_the_measured_one_and_left_right_are_radiological(tmp_path):
    folder = tmp_path / "vaka-1"
    _write_study(folder, side="left")
    key = pdf_report.load_key_slice(_old_case(), folder)
    assert key.caption == "kesit 21/40"
    columns = np.flatnonzero((key.labels > 0).any(axis=0))
    assert columns.min() > key.labels.shape[1] / 2                 # patient's left is on the right


def test_key_slice_is_the_measured_one_when_slices_run_downwards(tmp_path):
    folder = tmp_path / "vaka-1"
    affine = np.diag([1.0, 1.0, -1.0, 1.0])
    _write_study(folder, affine=affine)
    labels = np.zeros(SHAPE, np.uint8)
    labels[14:24, 30:44, 10] = 2                                   # stored index 10, the 30th from the feet
    nib.save(nib.Nifti1Image(labels, affine), folder / "seg.nii.gz")
    diameters = {"long": 10.0, "short": 9.0, "slice_index": 29, "num_slices": 40}       # counted from the feet
    key = pdf_report.load_key_slice(_old_case(analysis=_analysis(diameters_mm=diameters)), folder)
    assert key.caption == "kesit 30/40" and (key.labels > 0).any()


def test_panel_keeps_true_proportions_and_draws_an_outline_not_a_fill(tmp_path):
    folder = tmp_path / "vaka-1"
    _write_study(folder, affine=np.diag([2.0, 1.0, 1.0, 1.0]))     # pixels twice as wide as tall
    key = pdf_report.load_key_slice(_old_case(), folder)
    fov = pdf_report.field_of_view([key])
    picture = np.asarray(pdf_report.render_panel(key, "flair", fov, outline=True)).astype(int)
    brain = picture.sum(axis=2) > 0
    width = np.ptp(np.flatnonzero(brain.any(axis=0))) + 1
    height = np.ptp(np.flatnonzero(brain.any(axis=1))) + 1
    assert width / height == pytest.approx(44 * 2 / 60, rel=0.05)
    edema = (picture == pdf_report.LABEL_COLORS[2]).all(axis=2)
    area = (key.labels == 2).sum() * 2 * pdf_report.PIXELS_PER_MM**2
    assert 0 < edema.sum() < 0.7 * area


def test_comparison_shows_both_studies_and_every_caution(tmp_path, printed):
    earlier, later = _old_case("once", study_date="2026-01-10", name="İlk"), _old_case("sonra")
    for case, side in ((earlier, "left"), (later, "right")):
        _write_study(tmp_path / case["id"], side=side)
        (tmp_path / case["id"] / "case.json").write_text(json.dumps(case), encoding="utf-8")
    comparison = compare_cases(earlier, later)
    comparison["cautions"] = [{"code": "side_changed", "message": "Taraf değişti."}]
    comparison["same_model"] = None
    pdf_report.build_report(later, tmp_path / "sonra", comparison=comparison)
    text = _all_text(printed)
    for expected in ("Önceki, FLAIR, kesit 21/40", "Sonraki, T1ce, kesit 21/40", "hizalanmadı", "Taraf değişti.",
                     "doğrulanamadı", comparison["sentence"]):
        assert expected in text, expected
    assert max(page for page, _, _ in printed) == 2


def test_comparison_survives_a_missing_previous_folder(tmp_path):
    earlier, later = _old_case("silinmis", study_date="2026-01-10"), _old_case("sonra")
    _write_study(tmp_path / "sonra")
    assert pdf_report.build_report(later, tmp_path / "sonra", comparison=compare_cases(earlier, later))


# ---- wording that must not mislead ------------------------------------------------------------
@pytest.mark.parametrize("reviewed, current, remark", [
    (0, None, None), (2, 2, None),
    (None, None, None),                                     # saved before revisions were counted
    (0, 2, "modelin ilk çizimi içindir"),
    (1, 2, "sürüm 1"),                                      # corrected again after the review
    (2, None, "sürüm 2"),                                   # the reviewed correction was undone
])
def test_a_review_of_another_mask_is_not_shown_as_current(tmp_path, printed, reviewed, current, remark):
    folder = tmp_path / "vaka-1"
    _write_study(folder)
    _write_study(folder, mask="seg_corrected")
    review = {"verdict": "ok", "note": "", "saved_at": "2026-12-21T23:30:00"}       # after every correction
    if reviewed is not None:
        review["correction_revision"] = reviewed
    correction = current and {"saved_at": "2026-12-21T23:05:00", "revision": current, "summary": "Özet.",
                              "analysis": _analysis(10.0), "changed_cm3": 2.3}
    pdf_report.build_report(_old_case(review=review, correction=correction), folder)
    text = _all_text(printed)
    if remark:
        assert "Önceki çizim: Uygun" in text and remark in text
    else:
        assert "Çizim: Uygun" in text and "Önceki çizim" not in text


def test_both_patient_labels_are_printed_in_the_comparison(tmp_path, printed):
    earlier = _old_case("once", study_date="2026-01-10", patient="Hasta 8")
    _write_study(tmp_path / "sonra")
    for other, expected in ((earlier, "Hasta etiketi: önceki Hasta 8, sonraki Hasta 7"),
                            (earlier | {"patient": None}, "Hasta etiketi: önceki belirtilmedi, sonraki Hasta 7")):
        printed.clear()
        later = _old_case("sonra")
        pdf_report.build_report(later, tmp_path / "sonra", comparison=compare_cases(other, later))
        text = _all_text(printed)
        assert expected in text and "aynı hasta" in text


def test_unsaved_code_changes_are_visible_in_the_provenance_line():
    commit = "0e54ccd" + "1" * 33
    def line(value):
        return pdf_report.provenance_line({"provenance": {"git_commit": value}})
    assert "kod 0e54ccd (değiştirilmiş)" in line(commit + "-dirty")
    assert line(commit).endswith("kod 0e54ccd")


def test_an_unchanged_diameter_has_a_unit(tmp_path, printed):
    earlier, later = _old_case("once", study_date="2026-01-10"), _old_case("sonra")
    _write_study(tmp_path / "sonra")
    pdf_report.build_report(later, tmp_path / "sonra", comparison=compare_cases(earlier, later))
    assert "0 / 0 mm" in [text for _, _, text in printed]


# ---- left and right, spelled out ------------------------------------------------------------------
@pytest.mark.parametrize("side, word, other", [("left", "Sol", "Sağ"), ("right", "Sağ", "Sol")])
def test_tables_name_the_patients_side(side, word, other):
    facts = dict((label, (value, remark)) for label, value, remark in pdf_report.measurement_facts(_analysis(side=side)))
    assert facts["Taraf ve orta hat (yaklaşık)"][0] == f"{word}, orta hattı geçmiyor"
    both = pdf_report.measurement_facts(_analysis(side=side, bilateral=True))
    assert any(remark == f"ayrı odaklar; en büyüğü {word.lower()} tarafta" for _, _, remark in both)
    opposite = {"left": "right", "right": "left"}[side]
    lesions = [_lesion(8.0) | {"side": side, "crosses_midline": False}, _lesion(4.0) | {"side": opposite}]
    _, rows, _ = pdf_report.lesion_table(_analysis(lesions=lesions))
    assert [row[1] for row in rows] == [word, f"{other}, orta hattı geçiyor"]


def test_picture_labels_stand_on_the_side_where_the_anatomy_is(tmp_path, monkeypatch):
    """The patient's left focus is drawn on the right half of the picture, and "Sol" is written there."""
    folder = tmp_path / "vaka-1"
    _write_study(folder, side="left")
    key = pdf_report.load_key_slice(_old_case(), folder)
    fov = pdf_report.field_of_view([key])
    picture = pdf_report.render_panel(key, "flair", fov, outline=True)
    coloured = (np.asarray(picture).astype(int) == pdf_report.LABEL_COLORS[2]).all(axis=2)
    assert np.flatnonzero(coloured.any(axis=0)).min() > picture.width / 2

    placed = {}
    real = pdf_report._Report.cell

    def cell(self, w=None, h=None, text="", *args, **kwargs):
        if text in ("Sol", "Sağ"):
            room = w - self.get_string_width(text)
            placed[text] = self.x + {"L": 0, "C": room / 2, "R": room}[kwargs["align"]]
        return real(self, w, h, text, *args, **kwargs)

    monkeypatch.setattr(pdf_report._Report, "cell", cell)
    pdf = pdf_report._Report()
    pdf.add_page()
    pdf.panel(pdf_report.Panel("FLAIR", picture), 20, 20, 60, fov)
    assert 20 <= placed["Sağ"] < 30 and 70 < placed["Sol"] < 80
