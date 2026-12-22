"""Tests for turning a predicted label map into measurements a radiologist can use."""

import numpy as np
import pytest

from src.brats.analysis import analyze_segmentation, summary_sentence

RAS = np.eye(4)                              # voxel index i grows toward patient Right
LPS = np.diag([-1.0, -1.0, 1.0, 1.0])        # BraTS-like: index i grows toward patient Left


def _volume_with_box(i=(10, 30), j=(20, 30), k=(5, 15), shape=(64, 64, 32)):
    labels = np.zeros(shape, dtype=np.uint8)
    labels[i[0]:i[1], j[0]:j[1], k[0]:k[1]] = 2        # edema
    labels[i[0] + 2:i[1] - 2, j[0] + 2:j[1] - 2, k[0] + 2:k[1] - 2] = 1
    labels[i[0] + 4:i[1] - 4, j[0] + 4:j[1] - 4, k[0] + 4:k[1] - 4] = 4
    return labels


def test_volumes_are_reported_in_cm3_using_voxel_size():
    labels = _volume_with_box()
    one_mm = analyze_segmentation(labels, RAS)
    two_mm = analyze_segmentation(labels, np.diag([2.0, 2.0, 2.0, 1.0]))
    assert one_mm["volumes_cm3"]["WT"] == pytest.approx(20 * 10 * 10 / 1000)
    assert two_mm["volumes_cm3"]["WT"] == pytest.approx(8 * one_mm["volumes_cm3"]["WT"])
    assert one_mm["volumes_cm3"]["ET"] <= one_mm["volumes_cm3"]["TC"] <= one_mm["volumes_cm3"]["WT"]


def test_side_follows_patient_orientation_not_array_order():
    labels = _volume_with_box(i=(10, 30))        # low i half of the array
    assert analyze_segmentation(labels, RAS)["side"] == "left"    # i grows to Right, so low i = Left
    assert analyze_segmentation(labels, LPS)["side"] == "right"   # i grows to Left, so low i = Right


def test_midline_crossing_is_flagged_only_when_both_sides_hold_tumour():
    one_side = analyze_segmentation(_volume_with_box(i=(10, 30)), RAS)
    both_sides = analyze_segmentation(_volume_with_box(i=(22, 42)), RAS)   # midline at i = 31.5
    assert one_side["crosses_midline"] is False
    assert both_sides["crosses_midline"] is True


def test_midline_comes_from_the_brain_mask_when_given():
    labels = _volume_with_box(i=(10, 30))
    brain = np.zeros(labels.shape, dtype=bool)
    brain[0:40] = True                            # brain is off-centre in the array: midline at 19.5
    assert analyze_segmentation(labels, RAS, brain_mask=brain)["crosses_midline"] is True


def test_diameters_measure_the_largest_axial_cross_section():
    labels = np.zeros((64, 64, 32), dtype=np.uint8)
    ii, jj = np.meshgrid(np.arange(64), np.arange(64), indexing="ij")
    labels[((ii - 32) ** 2 + (jj - 32) ** 2) <= 5 ** 2, 8] = 2      # small disc on slice 8
    labels[((ii - 32) / 15.0) ** 2 + ((jj - 32) / 8.0) ** 2 <= 1, 20] = 2   # 30 x 16 ellipse on slice 20
    result = analyze_segmentation(labels, RAS)
    assert result["diameters_mm"]["slice_index"] == 20
    assert result["diameters_mm"]["num_slices"] == 32
    assert result["diameters_mm"]["long"] == pytest.approx(30, abs=1.5)
    assert result["diameters_mm"]["short"] == pytest.approx(16, abs=1.5)
    assert result["key_voxel"][2] == 20


def test_diameters_scale_with_in_plane_voxel_size():
    labels = np.zeros((64, 64, 8), dtype=np.uint8)
    labels[20:40, 30:40, 4] = 2
    a = analyze_segmentation(labels, RAS)["diameters_mm"]
    b = analyze_segmentation(labels, np.diag([2.0, 2.0, 5.0, 1.0]))["diameters_mm"]
    assert b["long"] == pytest.approx(2 * a["long"])


def test_key_point_is_given_in_scanner_millimetres():
    affine = np.diag([-1.0, -1.0, 1.0, 1.0])
    affine[:3, 3] = [0.0, 239.0, 0.0]
    result = analyze_segmentation(_volume_with_box(), affine)
    i, j, k = result["key_voxel"]
    assert result["key_mm"] == pytest.approx([-i, 239 - j, k])
    assert _volume_with_box()[i, j, k] > 0        # the point we jump to is inside the tumour


def test_empty_prediction_reports_no_tumour_without_crashing():
    result = analyze_segmentation(np.zeros((16, 16, 16), dtype=np.uint8), RAS)
    assert result["has_tumor"] is False
    assert result["volumes_cm3"] == {"TC": 0.0, "WT": 0.0, "ET": 0.0}
    assert result["diameters_mm"] is None and result["side"] is None
    assert "işaretlemedi" in summary_sentence(result)


def test_summary_sentence_states_the_measurements_in_turkish():
    result = analyze_segmentation(_volume_with_box(), LPS)
    text = summary_sentence(result)
    assert "Sağ hemisferde" in text
    assert "2,0 cm³" in text                       # whole tumour, decimal comma
    assert "Orta hattı geçmiyor" in text
    assert f"kesit {result['diameters_mm']['slice_index'] + 1}/32" in text


def test_summary_sentence_says_when_nothing_enhances():
    labels = np.zeros((32, 32, 16), dtype=np.uint8)
    labels[4:12, 4:12, 4:10] = 2
    assert "Kontrast tutan bölge işaretlenmedi" in summary_sentence(analyze_segmentation(labels, RAS))


# ---- several foci -----------------------------------------------------------
def _disc(labels, centre, radius, k, value=2):
    ii, jj = np.meshgrid(np.arange(labels.shape[0]), np.arange(labels.shape[1]), indexing="ij")
    labels[(ii - centre[0]) ** 2 + (jj - centre[1]) ** 2 <= radius**2, k] = value


def _length(line):
    return float(np.linalg.norm(np.subtract(*line)))


def _two_foci():
    """A 20 mm focus on each side, 100 mm apart; the one at low index is one slice thicker."""
    labels = np.zeros((160, 100, 40), dtype=np.uint8)
    _disc(labels, (30, 50), 10, slice(10, 21))
    _disc(labels, (130, 50), 10, slice(10, 20))
    return labels


def test_separate_foci_are_measured_one_by_one():
    result = analyze_segmentation(_two_foci(), LPS)
    d = result["diameters_mm"]
    assert d["long"] == pytest.approx(20, abs=0.5) and d["short"] == pytest.approx(20, abs=1)   # not 120 x 20
    assert [f["index"] for f in result["lesions"]] == [1, 2]
    first, second = result["lesions"]
    assert first["volumes_cm3"]["WT"] > second["volumes_cm3"]["WT"]                     # largest first
    assert first["volumes_cm3"]["WT"] + second["volumes_cm3"]["WT"] == pytest.approx(result["volumes_cm3"]["WT"])
    assert (first["side"], second["side"]) == ("right", "left") and result["side"] == "right"
    assert result["key_voxel"] == first["key_voxel"] and result["key_mm"] == first["key_mm"]
    assert result["crosses_midline"] is False and result["bilateral"] is True
    text = summary_sentence(result)
    assert "2 ayrı odak" in text and "Her iki hemisferde" in text and "yaklaşık" in text


def test_a_focus_that_crosses_the_midline_is_not_called_bilateral():
    labels = _two_foci()
    _disc(labels, (80, 20), 12, slice(25, 30))
    result = analyze_segmentation(labels, LPS)
    assert len(result["lesions"]) == 3
    assert result["bilateral"] is False
    assert result["crosses_midline"] is True      # one of the foci does, even if it is not the largest


def test_small_pieces_are_counted_but_not_listed():
    labels = _two_foci()
    labels[5, 5, 5] = 2
    labels[150, 90, 35] = 4
    result = analyze_segmentation(labels, LPS)
    assert len(result["lesions"]) == 2
    assert result["specks"] == {"count": 2, "volume_cm3": pytest.approx(0.002)}
    assert result["volumes_cm3"]["WT"] == pytest.approx((labels > 0).sum() / 1000)       # nothing is deleted


def test_a_single_marked_voxel_is_never_called_a_mass():
    labels = np.zeros((32, 32, 16), dtype=np.uint8)
    labels[8, 9, 5] = 4
    result = analyze_segmentation(labels, LPS)
    assert result["has_tumor"] is True and result["lesions"] == [] and result["specks"]["count"] == 1
    assert (result["diameters_mm"]["long"], result["diameters_mm"]["short"]) == (1.0, 1.0)
    assert result["key_voxel"] == [8, 9, 5]
    text = summary_sentence(result)
    assert "kitle" not in text and "çok küçük" in text and "0,1 cm³" in text


@pytest.mark.parametrize("pixels, expected", [
    ([(5, 5)], (1, 1)),
    ([(5, 5), (6, 5)], (2, 1)),
    ([(5, j) for j in range(5, 15)], (10, 1)),
])
def test_diameters_of_one_pixel_thin_regions_count_the_pixels_themselves(pixels, expected):
    labels = np.zeros((32, 32, 4), dtype=np.uint8)
    for i, j in pixels:
        labels[i, j, 2] = 2
    d = analyze_segmentation(labels, LPS)["diameters_mm"]
    assert (d["long"], d["short"]) == pytest.approx(expected)
    assert _length(d["line_long_mm"]) == pytest.approx(d["long"])


def test_short_diameter_is_a_chord_inside_the_region_not_the_total_width():
    # A flat "V": 40 mm wide and 20 mm deep, but each arm is only a few mm thick.
    labels = np.zeros((64, 64, 4), dtype=np.uint8)
    for i in range(10, 51):
        depth = 20 - abs(i - 30)
        labels[i, 10 + depth:14 + depth, 2] = 2
    d = analyze_segmentation(labels, LPS)["diameters_mm"]
    assert d["long"] == pytest.approx(40, abs=0.5)
    assert 3 <= d["short"] < 5                      # one arm at the tip of the V, not the 23 mm of the whole shape


def test_two_islands_of_one_focus_on_the_same_slice_are_not_measured_across_the_gap():
    labels = np.zeros((100, 64, 20), dtype=np.uint8)
    _disc(labels, (20, 30), 8, slice(5, 10))
    _disc(labels, (70, 30), 8, slice(5, 10))
    labels[20:71, 30, 10] = 2                        # a thin bridge joins them one slice higher
    result = analyze_segmentation(labels, LPS)
    assert len(result["lesions"]) == 1
    assert result["diameters_mm"]["long"] == pytest.approx(16, abs=0.5)


def test_diameter_lines_are_perpendicular_and_drawn_in_scanner_millimetres():
    labels = np.zeros((64, 64, 32), dtype=np.uint8)
    ii, jj = np.meshgrid(np.arange(64), np.arange(64), indexing="ij")
    u, v = (ii - 30) * 0.8 + (jj - 34) * 0.6, -(ii - 30) * 0.6 + (jj - 34) * 0.8
    labels[(u / 20) ** 2 + (v / 8) ** 2 <= 1, 12] = 2
    affine = np.diag([-1.0, -1.0, 3.0, 1.0])
    affine[:3, 3] = [12.0, 40.0, -20.0]
    d = analyze_segmentation(labels, affine)["diameters_mm"]
    long_line, short_line = np.array(d["line_long_mm"]), np.array(d["line_short_mm"])
    assert _length(long_line) == pytest.approx(d["long"]) and d["long"] == pytest.approx(40, abs=1)
    assert _length(short_line) == pytest.approx(d["short"]) and d["short"] == pytest.approx(16, abs=1)
    assert np.dot(long_line[1] - long_line[0], short_line[1] - short_line[0]) == pytest.approx(0, abs=1e-6)
    assert np.allclose([p[2] for p in (*long_line, *short_line)], 12 * 3.0 - 20.0)    # both on slice 12
    centre = (np.linalg.inv(affine) @ [*short_line.mean(axis=0), 1.0])[:3]
    assert np.allclose(centre, [30, 34, 12], atol=2.5)


# ---- enhancing tumour --------------------------------------------------------
def test_enhancing_diameters_come_from_the_largest_enhancing_part():
    labels = _two_foci()
    _disc(labels, (30, 50), 3, slice(12, 15), value=4)
    _disc(labels, (130, 50), 6, slice(12, 15), value=4)      # the smaller focus enhances more
    result = analyze_segmentation(labels, LPS)
    et = result["et_diameters_mm"]
    assert et["long"] == pytest.approx(12, abs=0.5) and et["short"] == pytest.approx(12, abs=0.8)
    assert et["product_mm2"] == pytest.approx(et["long"] * et["short"])
    assert et["measurable"] is True and et["num_slices"] == 40
    assert result["lesions"][0]["et_diameters_mm"]["measurable"] is False       # 6 mm
    assert result["lesions"][1]["et_diameters_mm"] == et
    assert analyze_segmentation(_two_foci(), LPS)["et_diameters_mm"] is None


def test_an_enhancing_ring_is_measured_from_outer_edge_to_outer_edge():
    labels = np.zeros((80, 80, 5), dtype=np.uint8)
    _disc(labels, (40, 40), 20, 2, value=4)
    _disc(labels, (40, 40), 16, 2, value=1)
    labels[40:62, 39:42, 2] = np.where(labels[40:62, 39:42, 2] == 4, 1, labels[40:62, 39:42, 2])   # an open ring
    et = analyze_segmentation(labels, LPS)["et_diameters_mm"]
    assert et["long"] == pytest.approx(40, abs=1) and et["short"] == pytest.approx(39, abs=2)


# ---- slice profile and orientation --------------------------------------------
def test_slice_profile_adds_up_to_the_volumes_and_starts_at_the_bottom():
    labels = _volume_with_box()
    upside_down = np.diag([-2.0, -1.0, -3.0, 1.0])         # index 2 grows toward the feet
    profile = analyze_segmentation(labels, upside_down)["slice_profile"]
    assert profile["inferior_first"] is True and len(profile["edema_cm2"]) == 32
    for key, label in (("edema_cm2", 2), ("necrosis_cm2", 1), ("enhancing_cm2", 4)):
        expected = (labels == label).sum(axis=(0, 1))[::-1] * 2.0 / 100
        assert profile[key] == pytest.approx(expected.tolist())
    empty = analyze_segmentation(np.zeros((8, 8, 8), dtype=np.uint8), LPS)
    assert empty["slice_profile"]["edema_cm2"] == [0.0] * 8 and empty["lesions"] == []


@pytest.mark.parametrize("codes", ["RAS", "SAR", "PIL", "LPI", "RAI", "IAL"])
def test_measurements_do_not_depend_on_how_the_mask_is_stored(codes):
    import nibabel as nib
    from nibabel.orientations import axcodes2ornt, io_orientation, ornt_transform

    labels = _two_foci()
    _disc(labels, (33, 47), 5, slice(12, 15), value=4)
    image = nib.Nifti1Image(labels, np.diag([-1.0, -1.0, 2.0, 1.0]))
    copy = image.as_reoriented(ornt_transform(io_orientation(image.affine), axcodes2ornt(codes)))
    a = analyze_segmentation(labels, image.affine)
    b = analyze_segmentation(np.asarray(copy.dataobj), copy.affine)
    for key in ("volumes_cm3", "side", "crosses_midline", "bilateral", "slice_profile", "specks", "inferior_first"):
        assert a[key] == b[key]
    for key in ("long", "short", "line_long_mm", "line_short_mm"):
        assert np.allclose(a["diameters_mm"][key], b["diameters_mm"][key])
    assert np.allclose(a["key_mm"], b["key_mm"])
    # Voxel numbers belong to the stored file; slice numbers always count from the feet, as the viewer does.
    assert np.asarray(copy.dataobj)[tuple(b["key_voxel"])] > 0
    for name in ("slice_index", "num_slices"):
        assert b["diameters_mm"][name] == a["diameters_mm"][name]
        assert b["et_diameters_mm"][name] == a["et_diameters_mm"][name]
        assert [f["diameters_mm"][name] for f in b["lesions"]] == [f["diameters_mm"][name] for f in a["lesions"]]
    assert a["diameters_mm"]["num_slices"] == 40


def test_result_is_plain_json():
    import json

    json.dumps(analyze_segmentation(_two_foci(), LPS), allow_nan=False)


def test_summary_says_the_diameter_includes_edema_and_marks_estimates():
    text = summary_sentence(analyze_segmentation(_volume_with_box(), LPS))
    assert "ödem dahil" in text and text.count("yaklaşık") == 2


def test_summary_still_works_for_analyses_saved_before_the_new_fields():
    old = {"has_tumor": True, "volumes_cm3": {"WT": 12.0, "TC": 4.0, "ET": 2.0},
           "diameters_mm": {"long": 30.0, "short": 20.0, "slice_index": 7, "num_slices": 32},
           "side": "left", "crosses_midline": False, "key_voxel": [1, 2, 3], "key_mm": [0.0, 0.0, 0.0]}
    assert "Sol hemisferde" in summary_sentence(old)


def test_summary_of_a_corrected_mask_does_not_blame_the_model():
    empty = analyze_segmentation(np.zeros((16, 16, 16), dtype=np.uint8), RAS)
    speck = np.zeros((32, 32, 16), dtype=np.uint8)
    speck[8, 9, 5] = 4
    for analysis in (empty, analyze_segmentation(speck, LPS)):
        assert summary_sentence(analysis).startswith("Model ")
        text = summary_sentence(analysis, "corrected")
        assert text.startswith("Radyolog düzeltmesinde") and "Model" not in text
