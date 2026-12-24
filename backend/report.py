"""PDF report for one analysed case (fully local, Turkish, Unicode font).

How it is built:
1. The case is cleaned once, so characters the font cannot draw become "□" instead of vanishing.
2. The report is a list of blocks (header, table, images, ...). A block is never cut in two.
3. Every block is measured on a scratch page. Images may be drawn at several sizes;
   ``_choose_layout`` keeps the fewest pages and then the largest images that fit.

Measurements always come through backend.effective: a radiologist's correction wins over
the model, and the report says in words which one its numbers use.
"""

from __future__ import annotations

import itertools
import json
import unicodedata
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Callable

import nibabel as nib
import numpy as np
from fontTools.ttLib import TTFont
from fpdf import FPDF
from PIL import Image
from scipy import ndimage

from backend.compare import REGION_TEXT, percent_text, signed
from backend.cases import reference_scan
from backend.effective import corrected_mask_file, effective_analysis, effective_summary, measurement_source
from backend.model_info import external_result
from src.brats.data import brats_labels_to_regions
from src.brats.numbers import tr_number, tr_volume

FONTS = Path(__file__).parent / "assets" / "fonts"
FONT_FILES = {"": FONTS / "DejaVuSans.ttf", "B": FONTS / "DejaVuSans-Bold.ttf"}

# Same colours as the viewer: label value -> RGB.
LABEL_COLORS = {2: (239, 159, 39), 1: (55, 138, 221), 4: (226, 75, 74)}
LABEL_NAMES = {2: "Ödem", 1: "Nekrotik çekirdek", 4: "Kontrast tutan"}
REGION_NAMES = {"WT": "Tüm tümör (WT), ödem dahil", "TC": "Tümör çekirdeği (TC)", "ET": "Kontrast tutan (ET)"}
VERDICT_TEXT = {"ok": "Uygun", "partial": "Kısmen uygun", "wrong": "Hatalı"}
# Change map value -> (colour, name), as on the screen. Not the label colours: a map and an outline must never be mixed up.
CHANGE_COLORS = {2: ((255, 201, 60), "Büyüyen"), 3: ((76, 141, 255), "Küçülen"),
                 1: ((205, 209, 214), "Kalan (sınır çizgisi)")}
SEQUENCE_NAMES = {"flair": "FLAIR", "t1ce": "T1ce", "t1": "T1", "t2": "T2"}

DISCLAIMER = (
    "Tıbbi cihaz değildir. Araştırma amaçlı otomatik çıktıdır; tanı ya da tedavi kararı için kullanılamaz, "
    "radyoloji uzmanı doğrulamalıdır."
)
MISSING_GLYPH = "□"

# Page geometry in mm (A4 is 210 × 297).
MARGIN = 14
WIDTH = 210 - 2 * MARGIN
TOP, BOTTOM = 10, 297 - 19       # below BOTTOM is the footer
PANEL_GAP = 3

INK, SOFT, FAINT, RULE = (25, 28, 32), (85, 90, 98), (120, 125, 133), (205, 209, 214)
AMBER, RED, NAVY = (133, 82, 0), (150, 28, 28), (30, 58, 95)


# ---- text helpers -----------------------------------------------------------------
@lru_cache(maxsize=1)
def _drawable() -> frozenset[int]:
    """Characters that both report fonts can draw."""
    covered = []
    for path in FONT_FILES.values():
        with TTFont(path, lazy=True) as font:
            covered.append(set(font.getBestCmap()))
    return frozenset(covered[0] & covered[1])


def clean_text(text: str) -> str:
    """Make a user's text printable: what the font lacks becomes a visible "□".

    fpdf prints nothing at all for a missing glyph, so a name written in Chinese would silently
    disappear from the report. NFC first, because "s" + a separate cedilla is one letter, "ş".
    """
    out = []
    for char in unicodedata.normalize("NFC", text):
        category = unicodedata.category(char)
        if char == "\n":
            out.append(char)
        elif category == "Cc":
            out.append(" ")           # tabs and other control characters
        elif category == "Cf" or 0xFE00 <= ord(char) <= 0xFE0F:
            continue                  # invisible by definition (zero-width joiner, emoji style mark)
        else:
            out.append(char if ord(char) in _drawable() else MISSING_GLYPH)
    return "".join(out)


def _clean(value):
    """``clean_text`` on every string inside a case or comparison."""
    if isinstance(value, str):
        return clean_text(value)
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clean(v) for v in value]
    return value


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value)


def _num(value: float | None, digits: int = 1) -> str:
    """Turkish decimal comma; "–" when there is no value, never a made-up 0."""
    return tr_number(value, digits) if _is_number(value) else "–"


def _volume(value: float | None) -> str:
    return tr_volume(value) if _is_number(value) else "–"


def _date_tr(iso: str | None) -> str:
    """"2026-03-05" -> "05.03.2026"; missing -> "tarih yok"."""
    return datetime.fromisoformat(iso).strftime("%d.%m.%Y") if iso else "tarih yok"


def _time_tr(iso: str | None) -> str:
    try:
        return datetime.fromisoformat(iso).strftime("%d.%m.%Y %H:%M")
    except (TypeError, ValueError):
        return "zaman kaydı yok"


def _size(diameters: dict) -> str:
    return f"{_num(diameters.get('long'), 0)} × {_num(diameters.get('short'), 0)} mm"


def _slice_text(diameters: dict) -> str:
    return f"kesit {diameters['slice_index'] + 1}/{diameters['num_slices']}"


def hd95_line(hd95: dict | None) -> str | None:
    """"Ortalama HD95 (mm): WT 4,3 · TC 6,5 · ET yok", or None when there is nothing to show.

    ``hd95`` is ``model_info``'s ``test_hd95``: None for summaries written before
    HD95 existed, and a region's mean is None when HD95 was undefined in every
    test case. Such a region says "yok"; no number is made up for it.
    """
    if not isinstance(hd95, dict) or all(hd95.get(r) is None for r in ("WT", "TC", "ET")):
        return None
    parts = [f"{r} {'yok' if hd95.get(r) is None else _num(hd95[r], 1)}" for r in ("WT", "TC", "ET")]
    return "Ortalama HD95 (mm): " + " · ".join(parts)


# ---- what the report says (no drawing here, so it can be tested directly) -----------
def source_sentence(case: dict) -> str:
    """Which mask the numbers come from. Always printed."""
    if measurement_source(case) == "model":
        return "Ölçümler modelin çiziminden gelir; elle düzeltme yoktur."
    correction = case["correction"]
    revision = f"sürüm {correction['revision']}, " if correction.get("revision") else ""
    text = (f"Ölçümler radyologun düzelttiği çizimden gelir ({revision}"
            f"{_time_tr(correction.get('saved_at'))}). Modelin ilk çizimi yalnızca karşılaştırma içindir. "
            "Dice: iki çizimin örtüşmesi (1 = aynı).")
    if _is_number(correction.get("changed_cm3")):
        text += f" Değiştirilen hacim {_volume(correction['changed_cm3'])} cm³."
    return text


def stability_sentence(case: dict) -> str | None:
    stability = case.get("stability") or {}
    if stability.get("status") != "done" or not stability.get("volumes_cm3"):
        return None
    text = (f"Model kararsızlığı: aynı tarama {stability.get('views') or 4} ayna görünümüyle analiz edildi; aralık, "
            "modelin çiziminin ne kadar oynadığıdır, doğruluk ya da güven ölçüsü değildir.")
    if _is_number(stability.get("disagree_cm3")):
        text += f" Görünümlerin ayrıştığı hacim {_volume(stability['disagree_cm3'])} cm³."
    return text


def volume_table(case: dict) -> tuple[list[str], list[list[str]]]:
    """Header and rows of the volume table; correction and stability add columns."""
    volumes = effective_analysis(case)["volumes_cm3"]
    corrected = measurement_source(case) == "corrected"
    stable = stability_sentence(case) is not None
    header = ["Hacim (cm³)", "Düzeltilmiş" if corrected else "Model"]
    if corrected:
        header += ["Model (ilk çizim)", "Fark", "Dice"]
    if stable:
        header += ["Model kararsızlığı"]
    rows = []
    for region in ("WT", "TC", "ET"):
        row = [REGION_NAMES[region], _volume(volumes[region])]
        if corrected:
            before = case["analysis"]["volumes_cm3"][region]
            dice = (case["correction"].get("dice_vs_model") or {}).get(region)
            row += [_volume(before), signed(volumes[region] - before), _num(dice, 2)]
        if stable:
            spread = case["stability"]["volumes_cm3"].get(region) or {}
            row.append(f"{_volume(spread.get('min'))} – {_volume(spread.get('max'))}")
        rows.append(row)
    return header, rows


def measurement_facts(analysis: dict) -> list[tuple[str, str, str]]:
    """(label, value, small remark) for everything that is not a volume."""
    if not analysis["has_tumor"]:
        return []
    facts = []
    whole = analysis.get("diameters_mm")
    if whole:
        facts.append(("En geniş aksiyel çap, ödem dahil", _size(whole), _slice_text(whole)))
    enhancing = analysis.get("et_diameters_mm")
    if enhancing:
        remark = f"{_num(enhancing.get('product_mm2'), 0)} mm², {_slice_text(enhancing)}; "
        if enhancing.get("measurable") is False:
            remark += "kısa çap <10 mm; "
        facts.append(("Kontrast tutan, uzun × dik (çarpım)", _size(enhancing), remark + "RANO değerlendirmesi değildir"))
    elif "et_diameters_mm" in analysis:
        facts.append(("Kontrast tutan, uzun × dik (çarpım)", "–", "kontrast tutan bölge işaretlenmedi"))

    side = {"left": "Sol", "right": "Sağ"}.get(analysis.get("side"), "–")
    crosses = analysis.get("crosses_midline")
    midline = "" if crosses is None else ", orta hattı geçiyor" if crosses else ", orta hattı geçmiyor"
    if analysis.get("bilateral"):
        facts.append(("Taraf ve orta hat (yaklaşık)", "İki taraf" + midline,
                      f"ayrı odaklar; en büyüğü {side.lower()} tarafta"))
    else:
        facts.append(("Taraf ve orta hat (yaklaşık)", side + midline, ""))

    if "lesions" in analysis:
        specks = analysis.get("specks") or {}
        remark = "0,1 cm³ ve üzeri"
        if specks.get("count"):
            remark += (f"; ayrıca {specks['count']} küçük parça, toplam {_volume(specks.get('volume_cm3'))} cm³ "
                       "(hacme dahil)")
        facts.append(("Ayrı odak sayısı", str(len(analysis["lesions"])), remark))
    return facts


MAX_LESIONS = 8


def lesion_table(analysis: dict) -> tuple[list[str], list[list[str]], str] | None:
    """Table of separate lesions, or None when there is at most one."""
    lesions = analysis.get("lesions") or []
    if len(lesions) < 2:
        return None
    header = ["Odak", "Taraf", "WT cm³", "TC cm³", "ET cm³", "WT çap (mm)", "ET çap (mm)", "Kesit"]
    rows = []
    for number, lesion in enumerate(lesions[:MAX_LESIONS], start=1):
        v, whole, enhancing = lesion["volumes_cm3"], lesion.get("diameters_mm"), lesion.get("et_diameters_mm")
        side = {"left": "Sol", "right": "Sağ"}.get(lesion.get("side"), "–")
        rows.append([str(number), side + (", orta hattı geçiyor" if lesion.get("crosses_midline") else ""),
                     _volume(v["WT"]), _volume(v["TC"]), _volume(v["ET"]),
                     _size(whole).removesuffix(" mm") if whole else "–",
                     _size(enhancing).removesuffix(" mm") if enhancing else "–",
                     str(whole["slice_index"] + 1) if whole else "–"])
    rest = lesions[MAX_LESIONS:]
    note = ""
    if rest:
        note = f"{len(rest)} küçük odak daha var (toplam {_volume(sum(x['volumes_cm3']['WT'] for x in rest))} cm³)."
    return header, rows, note


def model_table(model: dict) -> tuple[list[str], list[list[str]]] | None:
    """Test-set results per region, or None when the case has no ``test_stats``."""
    stats = model.get("test_stats")
    if not isinstance(stats, dict) or not stats.get("regions"):
        return None
    n = stats.get("n") or "?"
    header = ["Test grubu", "Ort. Dice [%95 GA]", "Dice < 0,5", "HD95 ortanca", "HD95 tanımsız"]
    rows = []
    for region in ("WT", "TC", "ET"):
        r = stats["regions"].get(region) or {}
        low, high = r.get("ci95") or (None, None)
        rows.append([region, f"{_num(r.get('mean'), 2)} [{_num(low, 2)}–{_num(high, 2)}]",
                     f"{r.get('below_half', '–')}/{n}", f"{_num(r.get('hd95_median'))} mm",
                     f"{r.get('hd95_undefined', '–')}/{n}"])
    return header, rows


GROUP_RESULT = "Bu sayılar grup sonucudur, bu hastanın güveni değildir."


def model_sentences(model: dict) -> list[str]:
    """Plain statements about the model and its limits."""
    lines = []
    dice = model.get("test_dice")
    if not model.get("test_stats") and not dice:
        lines.append("Bu modelin test başarısı ölçülmemiştir.")
    else:
        if not model.get("test_stats"):
            lines.append(f"Ayrılmış {model.get('test_cases') or '?'} test hastasında ortalama Dice: "
                         + " · ".join(f"{r} {_num(dice.get(r), 2)}" for r in ("WT", "TC", "ET")) + ".")
            hd95 = hd95_line(model.get("test_hd95"))
            if hd95:
                lines.append(f"{hd95} (sınırlar arası uzaklık, düşük iyi).")
        lines.append(GROUP_RESULT)
        if model.get("test_unverified"):
            lines.append("DOĞRULANMADI: Test sonuçlarının bu model dosyasına ait olduğu doğrulanamadı.")
    lines.append("Model yalnızca glioma (BraTS) gördü; menenjiyom, metastaz, inme ya da MS'i tanımaz, sağlıklı beyin "
                 "görmedi. Hizalı, kafatası çıkarılmış, 1 mm girdi bekler.")
    lines.append(external_sentence(external_result(model.get("sha256"))))
    return lines


def external_sentence(external: dict | None) -> str:
    """What is known about these weights on another hospital's data."""
    if not external:
        return "Bu model başka hastane verisiyle doğrulanmadı."
    low, high = external["ci95"]
    return (f"Başka hastane verisinde ({external['dataset']}, {external['patients']} hasta) ortalama Dice "
            f"{_num(external['dice_mean'], 2)} (%95 GA {_num(low, 2)}–{_num(high, 2)}). Başarı başka hastaneye "
            "olduğu gibi geçmeyebilir.")


def comparison_cautions(comparison: dict) -> list[str]:
    cautions = [c["message"] for c in comparison.get("cautions") or []]
    codes = {c.get("code") for c in comparison.get("cautions") or []}
    if "model_differs" not in codes:
        if comparison.get("same_model") is False:
            cautions.append("İki çalışma farklı model dosyalarıyla analiz edildi; farkın bir kısmı modelden gelebilir.")
        elif comparison.get("same_model") is None:
            cautions.append("İki çalışmanın aynı model dosyasıyla analiz edildiği doğrulanamadı.")
    return cautions


PREPARATION_SOURCES = {"dicom": "hastane DICOM'undan", "nifti": "ham NIfTI dosyalarından"}


def preparation_table(preparation: dict) -> tuple[list[str], list[list[str]]]:
    """Per sequence: how it was acquired and how well it was aligned."""
    header = ["Sekans", "Özgün voksel (mm)", "Kesit", "Hizalama uyumu (0–1)"]
    rows = []
    for role in SEQUENCE_NAMES:
        facts = preparation["roles"].get(role)
        if facts is None:
            continue
        quality = facts.get("registration_quality")
        rows.append([SEQUENCE_NAMES[role], " × ".join(f"{round(v, 2):g}".replace(".", ",") for v in facts["voxel_mm"]),
                     str(facts["num_slices"]), "referans" if role == preparation["reference_role"] else _num(quality, 2)])
    return header, rows


def preparation_sentence(preparation: dict) -> str:
    text = (f"Görüntüler {PREPARATION_SOURCES.get(preparation['source'], 'ham dosyalardan')} bu bilgisayarda hazırlandı: "
            + " ".join(step["message"] for step in preparation["steps"] if step["code"] in ("brain", "write")))
    if len(preparation["roles"]) > 1:
        text += (f" Sekanslar {SEQUENCE_NAMES[preparation['reference_role']]} üzerine yalnızca döndürülüp kaydırılarak "
                 "hizalandı (esnetme yok).")
    if preparation.get("missing"):
        text += " Eksik sekans: " + ", ".join(SEQUENCE_NAMES[m] for m in preparation["missing"]) + "."
    return text


def change_table(result: dict) -> tuple[list[str], list[list[str]]]:
    header = ["Değişim haritası (cm³)", "Büyüyen", "Küçülen", "Kalan", "Belirsizlik"]
    rows = []
    for region in ("WT", "TC", "ET"):
        v = result["regions"][region]
        rows.append([REGION_TEXT[region].capitalize(), _volume(v["grown_cm3"]), _volume(v["shrunk_cm3"]),
                     _volume(v["stable_cm3"]), "± " + _volume(result["boundary_uncertainty_cm3"][region])])
    return header, rows


def change_sentence(result: dict) -> str:
    text = ("Önceki çekim yenisinin üzerine hizalandı (döndürme ve kaydırma). Belirsizlik: tümör kenarının 1 mm oynamasının "
            "hacmi; bundan küçük büyüme ya da küçülme, hiç değişmemiş bir tümörde de çıkabilir.")
    foci = result.get("new_foci") or []
    if foci:
        text += f" Yeni ayrı odak: {len(foci)} (toplam {_volume(sum(f['volume_cm3'] for f in foci))} cm³)."
    return text


def provenance_line(case: dict) -> str:
    """Short fingerprints: enough to find the exact model file and inputs again."""
    provenance, model = case.get("provenance") or {}, case.get("model") or {}
    parts = [f"Model {model.get('name') or 'bilinmiyor'}"]
    if provenance.get("model_sha256"):
        parts[0] += f" #{provenance['model_sha256'][:10]}"
    if provenance.get("app_version"):
        parts.append(f"sürüm {provenance['app_version']}")
    if provenance.get("git_commit"):
        commit, _, changed = provenance["git_commit"].partition("-")
        # "-dirty": files differed from that commit, so the commit alone does not describe the code that ran.
        parts.append(f"kod {commit[:7]}" + (" (değiştirilmiş)" if changed else ""))
    hashes = provenance.get("input_sha256") or {}
    if hashes:
        parts.append("girdi " + " ".join(f"{SEQUENCE_NAMES.get(m, m)} #{h[:6]}" for m, h in hashes.items() if h))
    if not provenance:
        parts.append("eski kayıt, dosya özetleri yok")
    return " · ".join(parts)


# ---- images ------------------------------------------------------------------------
@dataclass
class KeySlice:
    """One axial slice of a study, already in radiological display."""

    planes: dict[str, np.ndarray]     # sequence name -> 2D image
    labels: np.ndarray | None         # BraTS labels, or None when the right mask is not on disk
    pixel_mm: tuple[float, float]     # (row, column) spacing
    caption: str                      # "kesit 69/155", numbered as in the measurements
    box_mm: tuple[float, float, float, float]   # top, bottom, left, right of the brain


def _to_display(plane: np.ndarray) -> np.ndarray:
    # plane[i, j]: i grows to patient Right, j to Anterior. Rotate so anterior is up,
    # then mirror so patient Right ends up on the picture's left (looking from the feet).
    return np.fliplr(np.rot90(plane))


def load_key_slice(case: dict, case_dir: Path, sequences: tuple[str, ...] = ("flair", "t1ce")) -> KeySlice | None:
    """The slice where the reported diameter was measured; the middle slice when nothing is marked."""
    reference_path = reference_scan(case_dir)
    original = nib.load(reference_path)
    # Reorienting to RAS makes the display code independent of how the file was stored. Its slices count
    # from the feet, and so does slice_index.
    flair = nib.as_closest_canonical(original)
    count = flair.shape[2]

    corrected = measurement_source(case) == "corrected"
    mask_path = case_dir / (corrected_mask_file(case) if corrected else "seg.nii.gz")
    # Never fall back to the model's outline next to corrected numbers: the two would disagree.
    labels = None
    if mask_path.is_file():
        volume = np.asarray(nib.as_closest_canonical(nib.load(mask_path)).dataobj).astype(np.uint8)
        labels = volume if volume.shape == flair.shape else None

    diameters = (effective_analysis(case) or {}).get("diameters_mm")
    if diameters and 0 <= diameters["slice_index"] < count:
        k = diameters["slice_index"]
    else:
        areas = brats_labels_to_regions(labels)[1].sum(axis=(0, 1)) if labels is not None else np.zeros(1)
        k = int(np.argmax(areas)) if areas.any() else count // 2

    planes = {}
    for name in sequences:
        path = case_dir / f"{name}.nii.gz"
        if not path.is_file():
            continue
        image = flair if path == reference_path else nib.as_closest_canonical(nib.load(path))
        if image.shape == flair.shape:
            planes[name] = _to_display(np.asarray(image.dataobj[:, :, k], dtype=np.float32))

    label_plane = _to_display(labels[:, :, k]) if labels is not None else None
    dx, dy = (float(v) for v in flair.header.get_zooms()[:2])
    # Crop to the brain, and never cut off a part of the mask.
    reference = np.nan_to_num(_to_display(np.asarray(flair.dataobj[:, :, k], dtype=np.float32)))
    inside = reference > 0.05 * np.percentile(reference, 99)
    if label_plane is not None:
        inside |= label_plane > 0
    if not inside.any():
        inside[:] = True
    rows, columns = np.flatnonzero(inside.any(axis=1)), np.flatnonzero(inside.any(axis=0))
    return KeySlice(planes, label_plane, (dy, dx), f"kesit {k + 1}/{count}",
                    (rows[0] * dy, (rows[-1] + 1) * dy, columns[0] * dx, (columns[-1] + 1) * dx))


def field_of_view(slices: list[KeySlice]) -> tuple[float, float]:
    """(height, width) in mm that holds the brain of every slice, so all panels share one scale."""
    height = max(s.box_mm[1] - s.box_mm[0] for s in slices) + 8
    width = max(s.box_mm[3] - s.box_mm[2] for s in slices) + 8
    # Keep the panel shape within what the page layout is designed for.
    return max(height, width * 1.1), max(width, height / 1.3)


def load_change_slices(later_dir: Path, folder: Path, role: str) -> list[tuple[KeySlice, KeySlice]]:
    """[(aligned earlier scan, later scan)] on the slice that grew most and the one that shrank most.

    ``labels`` of both hold the change map (0-3), not tumour labels.
    """
    def load(path: Path) -> nib.Nifti1Image:
        return nib.as_closest_canonical(nib.load(path))

    later, earlier, change = (load(p) for p in (
        later_dir / f"{role}.nii.gz", folder / "earlier_aligned.nii.gz", folder / "change.nii.gz"))
    labels = np.asarray(change.dataobj).astype(np.uint8)
    if not labels.any() or later.shape != labels.shape or earlier.shape != labels.shape:
        return []
    chosen: list[int] = []
    for value in (2, 3, 1):             # grown, shrunk; where nothing moved at all, the largest remaining part
        area = (labels == value).sum(axis=(0, 1))
        if area.any() and len(chosen) < 2 and int(np.argmax(area)) not in chosen and (value != 1 or not chosen):
            chosen.append(int(np.argmax(area)))
    dx, dy = (float(v) for v in later.header.get_zooms()[:2])
    pairs = []
    for k in chosen:
        plane = _to_display(labels[:, :, k])
        both = [np.nan_to_num(_to_display(np.asarray(image.dataobj[:, :, k], dtype=np.float32)))
                for image in (earlier, later)]
        inside = (both[1] > 0.05 * np.percentile(both[1], 99)) | (plane > 0)
        rows, columns = np.flatnonzero(inside.any(axis=1)), np.flatnonzero(inside.any(axis=0))
        box = (rows[0] * dy, (rows[-1] + 1) * dy, columns[0] * dx, (columns[-1] + 1) * dx)
        pairs.append(tuple(KeySlice({role: image}, plane, (dy, dx), f"kesit {k + 1}/{labels.shape[2]}", box)
                           for image in both))
    return pairs


PIXELS_PER_MM = 3


def _tint_change(picture: np.ndarray, change: np.ndarray) -> None:
    """New and gone tissue half transparent, the part that stayed only as an outline."""
    for value, (color, _) in CHANGE_COLORS.items():
        region = change == value
        edge = region & ~ndimage.binary_erosion(region, iterations=2)
        if value != 1:
            picture[region] = 0.5 * picture[region] + 0.5 * np.array(color)
        picture[edge] = color


def render_panel(key: KeySlice, sequence: str, fov: tuple[float, float], outline: bool, change: bool = False) -> Image.Image:
    """One picture: the slice at true proportions, optionally with the mask's outline.

    Only the border of each label is coloured, so the tissue below stays readable.
    ``change``: ``key.labels`` is a change map, drawn as areas.
    """
    plane = np.nan_to_num(key.planes[sequence])
    brain = plane[plane > 0]
    low, high = np.percentile(brain, [1, 99]) if brain.size else (0.0, 1.0)
    gray = (np.clip((plane - low) / max(high - low, 1e-6), 0, 1) * 255).astype(np.uint8)

    size = tuple(max(1, round(n * mm * PIXELS_PER_MM)) for n, mm in zip(plane.shape, key.pixel_mm))
    picture = np.asarray(Image.fromarray(gray).resize((size[1], size[0]), Image.BICUBIC))
    picture = np.repeat(picture[:, :, None], 3, axis=2).copy()
    if outline and key.labels is not None:
        # Nearest neighbour: the outline follows the voxels that were counted, not a smoothed copy.
        labels = np.asarray(Image.fromarray(key.labels).resize((size[1], size[0]), Image.NEAREST))
        if change:
            _tint_change(picture, labels)
        for label, color in () if change else LABEL_COLORS.items():
            region = labels == label
            picture[region & ~ndimage.binary_erosion(region, iterations=2)] = color

    # Paste centred on the brain; whatever lies outside the scan stays black.
    height, width = (round(v * PIXELS_PER_MM) for v in fov)
    top, bottom, left, right = key.box_mm
    y0 = round((top + bottom) / 2 * PIXELS_PER_MM) - height // 2
    x0 = round((left + right) / 2 * PIXELS_PER_MM) - width // 2
    canvas = Image.new("RGB", (width, height))
    canvas.paste(Image.fromarray(picture), (-x0, -y0))
    return canvas if outline else canvas.convert("L")


@dataclass
class Panel:
    title: str
    image: Image.Image


# ---- drawing ---------------------------------------------------------------------------
class _Report(FPDF):
    """A4 page with the report's fonts, a few text shortcuts and the footer."""

    def __init__(self, footer_lines: tuple[str, str] = ("", ""), total_pages: int = 1, page_format="A4"):
        super().__init__(format=page_format)
        for style, path in FONT_FILES.items():
            self.add_font("DejaVu", style, str(path))
        self.set_margins(MARGIN, TOP, MARGIN)
        self.set_auto_page_break(False)      # blocks are placed by _choose_layout
        self.c_margin = 0                    # text starts exactly at x, so columns line up
        self.footer_lines, self.total_pages = footer_lines, total_pages
        self.measuring = False

    def style(self, size: float, color=INK, bold: bool = False) -> None:
        self.set_font("DejaVu", "B" if bold else "", size)
        self.set_text_color(*color)

    def paragraph(self, text: str, size: float = 9, color=INK, bold: bool = False,
                  x: float = MARGIN, width: float = WIDTH) -> None:
        self.style(size, color, bold)
        self.set_x(x)
        # Left aligned: justified text in narrow columns opens distracting gaps.
        self.multi_cell(width, size * 0.5, text, align="L", new_x="LMARGIN", new_y="NEXT")

    def heading(self, text: str) -> None:
        self.paragraph(text, 10.5, NAVY, bold=True)
        self.ln(1)

    def rule(self, y: float | None = None, x: float = MARGIN, width: float = WIDTH, color=RULE) -> None:
        y = self.get_y() if y is None else y
        self.set_draw_color(*color)
        self.set_line_width(0.2)
        self.line(x, y, x + width, y)

    def table(self, header: list[str], rows: list[list[str]], widths: list[float], size: float = 9,
              left_columns: int = 1, bold_column: int = 1) -> None:
        """Numbers right-aligned under their header; ``bold_column`` is what the reader came for."""
        row_height = size * 0.58
        for index, row in enumerate([header, *rows]):
            self.style(size - 1.4 if index == 0 else size, SOFT if index == 0 else INK)
            for column, (cell_width, text) in enumerate(zip(widths, row)):
                if index:
                    self.style(size, INK, bold=column == bold_column)
                self.cell(cell_width, row_height, text, align="L" if column < left_columns else "R")
            self.ln(row_height)
            self.rule(width=sum(widths), color=RULE if index else FAINT)
        self.ln(0.8)

    def note_box(self, tag: str, text: str, color, fill) -> None:
        """Tinted box with a coloured left edge."""
        top = self.get_y()
        self.style(8.5)
        lines = self.multi_cell(WIDTH - 7, 4.3, f"{tag} {text}".strip(), align="L", dry_run=True, output="LINES")
        height = 4.3 * len(lines) + 2.4
        self.set_fill_color(*fill)
        self.rect(MARGIN, top, WIDTH, height, style="F")
        self.set_fill_color(*color)
        self.rect(MARGIN, top, 1.2, height, style="F")
        self.set_xy(MARGIN + 4, top + 1.2)
        self.style(8.5, color)
        self.multi_cell(WIDTH - 7, 4.3, f"**{tag}** {text}" if tag else text, align="L", markdown=bool(tag),
                        new_x="LMARGIN", new_y="NEXT")
        self.set_y(top + height)

    def footer(self) -> None:
        if self.measuring:
            return
        identity, provenance = self.footer_lines
        self.rule(BOTTOM + 3)
        self.set_y(BOTTOM + 4)
        self.style(6.8, INK, bold=True)
        self.cell(WIDTH, 3.6, DISCLAIMER, new_x="LMARGIN", new_y="NEXT")
        self.style(6.3, SOFT)
        self.cell(WIDTH, 3.4, self.fit(identity, WIDTH - 25))
        self.set_x(MARGIN)
        self.cell(WIDTH, 3.4, f"sayfa {self.page_no()}/{self.total_pages}", align="R", new_x="LMARGIN", new_y="NEXT")
        self.cell(WIDTH, 3.4, self.fit(provenance, WIDTH))

    def fit(self, text: str, width: float) -> str:
        """Shorten one line with "…" so it never runs over the margin."""
        if self.get_string_width(text) <= width:
            return text
        while text and self.get_string_width(text + "…") > width:
            text = text[:-1]
        return text + "…"

    def panel(self, panel: Panel, x: float, y: float, width: float, fov: tuple[float, float]) -> None:
        height = width * fov[0] / fov[1]
        self.style(7.5, INK, bold=True)
        self.set_xy(x, y)
        self.cell(width, 4, self.fit(panel.title, width))
        y += 4.3
        if not self.measuring:
            self.image(panel.image, x=x, y=y, w=width, h=height)
        self.style(6.5, (255, 255, 255))
        for text, align, row in (("Sağ", "L", y + 1), ("Sol", "R", y + 1)):
            self.set_xy(x + 1.2, row)
            self.cell(width - 2.4, 3, text, align=align)
        # 5 cm bar: lets the reader judge size without trusting the numbers.
        bar = 50 / fov[1] * width
        self.set_draw_color(255, 255, 255)
        self.set_line_width(0.4)
        self.line(x + width - 1.5 - bar, y + height - 1.6, x + width - 1.5, y + height - 1.6)
        self.set_xy(x + width - 1.5 - bar, y + height - 5)
        self.cell(bar, 3, "5 cm", align="C")
        self.set_y(y + height)

    def legend(self, x: float, vertical: bool, entries: list[tuple[tuple[int, int, int], str]]) -> None:
        """Colour key: a filled square per entry, in the colour used on the images."""
        self.set_x(x)
        for color, name in entries:
            left, top = (x if vertical else self.get_x()), self.get_y()
            self.set_fill_color(*color)
            self.rect(left, top + 0.8, 2.8, 2.8, style="F")
            self.set_xy(left + 4, top)
            self.style(8, INK)
            self.cell(self.get_string_width(name) + 6, 4.4, name)
            if vertical:
                self.set_xy(x, top + 5)


@dataclass
class Block:
    """A part of the report that stays on one page."""

    draw: Callable[[_Report], None]
    height: float = 0.0
    starts_page: bool = False
    glued: bool = False               # continues the block above, so no space between them


@dataclass
class ImageBlock:
    """Four pictures in a row, or two by two next to a text column; the size is picked by the layout."""

    heading: str
    panels: list[Panel]
    fov: tuple[float, float]
    notes: list[str]
    legend: bool = True
    change: bool = False              # the colours are those of a change map

    def options(self) -> list[float]:
        """Picture widths to try: below 50 mm (or fewer than four pictures) a single row, else two by two."""
        count = len(self.panels)
        row = min(60.0, (WIDTH - (count - 1) * PANEL_GAP) / count)
        return [row * 0.77, row * 0.9, row] + ([float(w) for w in range(50, 90, 3)] if count == 4 else [])

    def drawer(self, width: float) -> Callable[[_Report], None]:
        entries = list(CHANGE_COLORS.values()) if self.change else [(LABEL_COLORS[k], n) for k, n in LABEL_NAMES.items()]
        per_row = 2 if width >= 50 and len(self.panels) == 4 else len(self.panels)

        def draw(pdf: _Report) -> None:
            pdf.heading(self.heading)
            first = pdf.get_y()
            y = first
            for start in range(0, len(self.panels), per_row):
                for column, panel in enumerate(self.panels[start:start + per_row]):
                    pdf.panel(panel, MARGIN + column * (width + PANEL_GAP), y, width, self.fov)
                y = pdf.get_y() + 2
            bottom = pdf.get_y()
            x = MARGIN + 2 * (width + PANEL_GAP) + 2
            if per_row < len(self.panels) and 210 - MARGIN - x > 38:   # explanation in the free column on the right
                pdf.set_y(first + 4.3)
                if self.legend:
                    pdf.legend(x, True, entries)
                    pdf.ln(2)
                for note in self.notes:
                    pdf.paragraph(note, 8, SOFT, x=x, width=210 - MARGIN - x)
                    pdf.ln(1.5)
                pdf.set_y(max(bottom, pdf.get_y()))
            else:
                pdf.set_y(bottom + 1.5)
                x = MARGIN
                if self.legend:
                    pdf.legend(MARGIN, False, entries)
                    x = pdf.get_x() + 2
                pdf.set_y(bottom + 1.8)
                pdf.paragraph(" ".join(self.notes), 7.5, SOFT, x=x, width=210 - MARGIN - x)
        return draw


# ---- the blocks, in reading order --------------------------------------------------------
def _header(case: dict, now: datetime) -> Block:
    def draw(pdf: _Report) -> None:
        pdf.style(16, INK, bold=True)
        pdf.cell(WIDTH, 7, "Beyin MR segmentasyon raporu")
        pdf.set_x(MARGIN)
        pdf.style(9, NAVY, bold=True)
        pdf.cell(WIDTH, 7, "NeuraScan", align="R", new_x="LMARGIN", new_y="NEXT")
        pdf.paragraph("Yapay zekâ çizimine dayalı ölçüm raporu; tanı içermez.", 8, SOFT)
        pdf.ln(1.2)
        pdf.rule(color=INK)
        top = bottom = pdf.get_y() + 1.2
        x = MARGIN
        for label, value, width in (
            ("Hasta etiketi", case.get("patient") or "belirtilmedi", 54),
            ("Çalışma tarihi", _date_tr(case.get("study_date")), 32),
            ("Vaka adı", case["name"], 58),
            ("Rapor zamanı", now.strftime("%d.%m.%Y %H:%M"), 38),
        ):
            pdf.set_y(top)
            pdf.paragraph(label, 7, SOFT, x=x, width=width - 4)
            pdf.paragraph(value, 9.5, INK, bold=True, x=x, width=width - 4)
            bottom = max(bottom, pdf.get_y())
            x += width
        pdf.set_y(bottom + 1)
        pdf.rule()
    return Block(draw)


def _alerts(case: dict) -> Block | None:
    """Banners that must be seen before any number."""
    boxes = []
    if case.get("sample"):
        note = case.get("sample_note") or "Açık veri setinden alınmış örnek vakadır; gerçek bir hasta kaydı değildir."
        boxes.append(("AÇIK VERİ", note, NAVY, (228, 236, 247)))
    if (case.get("model") or {}).get("is_demo"):
        boxes.append(("DEMO MODEL", "Bu sonuç sahte veriyle eğitilmiş deneme modelinden gelmiştir. "
                                    "Hiçbir tıbbi anlamı yoktur.", RED, (252, 232, 232)))
    for warning in case.get("warnings") or []:
        # The preparation's milder remarks stand in its own section, next to what they are about.
        if warning.get("source") == "preparation" and warning["level"] != "strong" and case.get("preparation"):
            continue
        strong = warning["level"] == "strong"
        boxes.append(("ÖNEMLİ GİRDİ UYARISI:" if strong else "Girdi uyarısı:", warning["message"],
                      RED if strong else AMBER, (252, 232, 232) if strong else (253, 245, 228)))

    def draw(pdf: _Report) -> None:
        for index, box in enumerate(boxes):
            pdf.ln(1 if index else 0)
            pdf.note_box(*box)
    return Block(draw) if boxes else None


def _preparation(case: dict) -> Block | None:
    """What was done to the raw scans before the model saw them."""
    preparation = case.get("preparation")
    if not preparation:
        return None

    def draw(pdf: _Report) -> None:
        pdf.heading("Görüntü hazırlığı")
        pdf.table(*preparation_table(preparation), [40, 50, 30, 62], size=8.5)
        pdf.paragraph(preparation_sentence(preparation), 8.2)
        for warning in case.get("warnings") or []:
            if warning.get("source") == "preparation" and warning["level"] != "strong":
                pdf.ln(0.6)
                pdf.paragraph("Uyarı: " + warning["message"], 8.2, AMBER)
    return Block(draw)


def _finding(case: dict) -> Block:
    def draw(pdf: _Report) -> None:
        pdf.heading("Bulgu özeti")
        pdf.paragraph(effective_summary(case) or "Özet yok.", 10.5)
        if not effective_analysis(case)["has_tumor"]:
            pdf.ln(0.8)
            pdf.paragraph("Bu, çalışmada tümör olmadığı anlamına gelmez; görüntüleri radyolog değerlendirmelidir.",
                          8.5, SOFT)
    return Block(draw)


def _measurements(case: dict) -> Block:
    analysis = effective_analysis(case)

    def draw(pdf: _Report) -> None:
        pdf.heading("Ölçümler")
        if measurement_source(case) == "corrected":
            pdf.note_box("ELLE DÜZELTME", source_sentence(case), (20, 92, 70), (228, 243, 237))
            pdf.ln(1)
        header, rows = volume_table(case)
        first = 58
        columns = {"Düzeltilmiş": 24, "Model": 24, "Model (ilk çizim)": 30, "Fark": 17, "Dice": 14,
                   "Model kararsızlığı": 35}
        pdf.table(header, rows, [first] + [columns[name] for name in header[1:]])
        for label, value, remark in measurement_facts(analysis):
            pdf.style(9, INK)
            pdf.cell(first, 4.8, label)
            pdf.style(9, INK, bold=True)
            pdf.cell(pdf.get_string_width(value) + 2.5, 4.8, value)
            pdf.style(7.6, SOFT)
            # multi_cell, not cell: a long remark wraps, it is never cut.
            pdf.multi_cell(210 - MARGIN - pdf.get_x(), 4.8, remark, align="L", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(0.8)
        notes = [] if measurement_source(case) == "corrected" else [source_sentence(case)]
        if analysis["has_tumor"] and "et_diameters_mm" not in analysis:
            notes.append("Bu vaka eski sürümle ölçüldü: kontrast tutan çapı ve odak listesi kayıtta yok.")
        if stability_sentence(case):
            notes.append(stability_sentence(case))
        if notes:
            pdf.paragraph(" ".join(notes), 7.8, SOFT)
    return Block(draw)


def _lesions(case: dict) -> Block | None:
    table = lesion_table(effective_analysis(case))
    if table is None:
        return None
    header, rows, note = table

    def draw(pdf: _Report) -> None:
        pdf.heading("Ayrı odaklar (büyükten küçüğe)")
        pdf.table(header, rows, [12, 48, 18, 18, 18, 26, 26, 16], size=8.5, left_columns=2, bold_column=2)
        if note:
            pdf.paragraph(note, 7.8, SOFT)
    return Block(draw)


RADIOLOGICAL_NOTE = "Radyolojik gösterim: hastanın sağı soldadır."


def _mask_note(case: dict, key: KeySlice) -> str:
    corrected = measurement_source(case) == "corrected"
    if key.labels is None:
        return "Çizim dosyası bulunamadı; görüntüler çizimsiz verildi."
    if not (key.labels > 0).any():
        return "Bu kesitte işaretli bölge yok."
    return "Sınırlar elle düzeltilmiştir." if corrected else "Sınırlar modelin çizimidir."


def _case_images(case: dict, case_dir: Path) -> ImageBlock | None:
    if not reference_scan(case_dir).is_file():
        return None
    marked = effective_analysis(case)["has_tumor"]
    # Without a mask there is nothing to outline, so the space goes to the other two sequences.
    present = [m for m in SEQUENCE_NAMES if (case_dir / f"{m}.nii.gz").is_file()]
    key = load_key_slice(case, case_dir, tuple(present[:2] if marked else present))
    fov = field_of_view([key])
    panels = []
    for name in key.planes:
        panels.append(Panel(SEQUENCE_NAMES[name], render_panel(key, name, fov, outline=False)))
        if marked and key.labels is not None:
            panels.append(Panel(f"{SEQUENCE_NAMES[name]} + çizim", render_panel(key, name, fov, True)))
    heading = f"Anahtar {key.caption}: çapın ölçüldüğü aksiyel kesit" if marked else f"Orta aksiyel {key.caption}"
    return ImageBlock(heading, panels, fov, [_mask_note(case, key), RADIOLOGICAL_NOTE], legend=marked)


def _comparison_table(comparison: dict, aligned: bool = False) -> Block:
    earlier, later = comparison["earlier"], comparison["later"]

    def draw(pdf: _Report) -> None:
        pdf.heading("Önceki çalışmayla karşılaştırma")
        interval = f", aralık {comparison['days']} gün" if comparison.get("days") is not None else ""
        pdf.paragraph(f"Önceki: {earlier['name']} ({_date_tr(earlier.get('study_date'))})  →  "
                      f"Sonraki: {later['name']} ({_date_tr(later.get('study_date'))}){interval}", 9)
        pdf.paragraph(f"Hasta etiketi: önceki {earlier.get('patient') or 'belirtilmedi'}, "
                      f"sonraki {later.get('patient') or 'belirtilmedi'}", 9)
        pdf.ln(0.8)
        rows = []
        for region in ("WT", "TC", "ET"):
            v = comparison["volumes_cm3"][region]
            rows.append([f"{REGION_TEXT[region].capitalize()} hacmi (cm³)", _volume(v["before"]), _volume(v["after"]),
                         signed(v["change"]), percent_text(v)])
        d = comparison.get("diameters_mm") or {}
        if d.get("before") or d.get("after"):
            change = d.get("change")
            rows.append(["En geniş aksiyel çap, ödem dahil (mm)",
                         *(_size(d[k]).removesuffix(" mm") if d.get(k) else "–" for k in ("before", "after")),
                         f"{signed(change['long'], 0)} / {signed(change['short'], 0)} mm" if change else "–", ""])
        pdf.table(["", "Önceki", "Sonraki", "Değişim", "Yüzde"], rows, [70, 28, 28, 28, 28], bold_column=3)
        pdf.paragraph(comparison["sentence"], 9)
        sources = {"corrected": "elle düzeltme", "model": "model çizimi"}
        if earlier.get("source") or later.get("source"):
            pdf.ln(0.6)
            pdf.paragraph(f"Ölçüm kaynağı: önceki {sources.get(earlier.get('source'), 'bilinmiyor')}, "
                          f"sonraki {sources.get(later.get('source'), 'bilinmiyor')}.", 8, SOFT)
        for caution in comparison_cautions(comparison):
            pdf.ln(1)
            pdf.note_box("Dikkat:", caution, AMBER, (253, 245, 228))
        if not aligned:                 # with a change map the two scans *were* aligned
            pdf.ln(1)
            pdf.paragraph(comparison["note"], 8, SOFT)
    return Block(draw, starts_page=True)


def _change(record: dict) -> Block:
    """The change map in numbers, or why there is none."""
    result = record.get("result")

    def draw(pdf: _Report) -> None:
        pdf.heading("Değişim haritası")
        if record["status"] != "done":
            pdf.note_box("Harita çıkarılmadı:", record.get("error") or "sebep kaydedilmemiş.", AMBER, (253, 245, 228))
            return
        pdf.table(*change_table(result), [62, 30, 30, 30, 30], bold_column=1)
        pdf.paragraph(change_sentence(result), 8.5)
        for warning in result.get("warnings") or []:
            pdf.ln(1)
            pdf.note_box("Dikkat:", warning["message"], AMBER, (253, 245, 228))
        pdf.ln(0.8)
        pdf.paragraph(result["note"], 8, SOFT)
    return Block(draw)


def _change_images(record: dict, folder: Path, cases_dir: Path) -> ImageBlock | None:
    if record["status"] != "done":
        return None
    role = record["result"]["reference_role"]
    pairs = load_change_slices(cases_dir / record["later"], folder, role)
    if not pairs:
        return None
    fov = field_of_view([key for pair in pairs for key in pair])
    panels = []
    for earlier, later in pairs:
        panels.append(Panel(f"Önceki, {earlier.caption}", render_panel(earlier, role, fov, outline=False)))
        panels.append(Panel(f"Değişim, {later.caption}", render_panel(later, role, fov, True, change=True)))
    return ImageBlock(f"Değişimin yeri ({SEQUENCE_NAMES[role]}, tüm tümör)", panels, fov,
                      ["En çok büyüyen ve en çok küçülen kesit. Numaralar sonraki çekimindir.", RADIOLOGICAL_NOTE],
                      change=True)


def _comparison_images(case: dict, case_dir: Path, comparison: dict, aligned: bool = False,
                       other: dict | None = None) -> ImageBlock | None:
    """Both studies at the same scale: FLAIR pair, then T1ce pair."""
    slices = []
    for side in ("earlier", "later"):
        study, folder = case, case_dir
        if comparison[side]["id"] != case["id"]:
            # Cases are sibling folders; the id was already validated by the server.
            folder = case_dir.parent / comparison[side]["id"]
            if not ((folder / "case.json").is_file() and reference_scan(folder).is_file()):
                return None
            study = other or json.loads((folder / "case.json").read_text(encoding="utf-8"))
        slices.append((study, load_key_slice(study, folder)))
    fov = field_of_view([key for _, key in slices])
    panels = []
    for name in ("flair", "t1ce"):
        for title, (_, key) in zip(("Önceki", "Sonraki"), slices):
            if name in key.planes:
                panels.append(Panel(f"{title}, {SEQUENCE_NAMES[name]}, {key.caption}",
                                    render_panel(key, name, fov, outline=True)))
    notes = [("" if aligned else "İki çekim hizalanmadı: ") + ("Her" if aligned else "her")
             + " görüntü kendi çalışmasının anahtar kesitidir, düzeyler farklı olabilir. Ölçek aynıdır."]
    return ImageBlock("İki çalışmanın anahtar kesitleri", panels, fov, notes)


def _model(case: dict) -> Block:
    model = case.get("model") or {}

    def draw(pdf: _Report) -> None:
        pdf.heading("Model ve sınırları")
        stats = model_table(model)
        epoch = f", epoch {model['epoch']}" if model.get("epoch") else ""
        name = f"3D SegResNet, {model.get('name') or 'dosya adı bilinmiyor'}{epoch}."
        if stats:
            name += f" Eğitimde görülmeyen {model['test_stats'].get('n') or '?'} test hastasında:"
            pdf.paragraph(name, 8.5)
            pdf.ln(0.8)
            pdf.table(*stats, [24, 50, 34, 37, 37], size=8.5)
            pdf.paragraph("Dice: uzman çizimiyle örtüşme (1 = tam). GA: güven aralığı. HD95: sınırlar arası uzaklık; "
                          "bölge yalnızca birinde varsa tanımsız.", 7, SOFT)
            pdf.ln(0.6)
        else:
            pdf.paragraph(name, 8.5)
        for sentence in model_sentences(model):
            loud = sentence.startswith("DOĞRULANMADI")
            pdf.paragraph(sentence, 8.2, RED if loud else INK, bold=loud or sentence == GROUP_RESULT)
    return Block(draw)


NOTE_LINES_PER_BLOCK = 4


def _review(case: dict, scratch: _Report) -> list[Block]:
    """Heading + verdict, then the note in small pieces so that a long one can run over a page."""
    review = case.get("review") or {}
    status = VERDICT_TEXT.get(review.get("verdict"), review.get("verdict")) or "Henüz değerlendirilmedi."
    lines = []
    if review.get("note"):
        scratch.style(9)
        lines = scratch.multi_cell(WIDTH, 4.5, f"Not: {review['note']}", align="L", dry_run=True, output="LINES")
    # 0 = the model's own mask, n = correction n. The numbers decide, not the times: a correction that was undone
    # leaves no time behind. Reviews without the number are older than the first correction.
    judged, current = review.get("correction_revision", 0), (case.get("correction") or {}).get("revision", 0)
    outdated = bool(review) and judged != current
    remarks = []
    if outdated:
        remarks.append("Şu anki çizim için değildir: "
                       + (f"değiştirilen ya da geri alınan düzeltme (sürüm {judged}) içindir." if judged
                          else "düzeltmeden önce yapıldı, modelin ilk çizimi içindir."))
    if review and case.get("reviews"):
        remarks.append(f"Kayıtta {len(case['reviews'])} eski değerlendirme daha var.")

    def pieces(chunk: list[str]) -> Callable[[_Report], None]:
        def draw(pdf: _Report) -> None:
            for line in chunk:
                pdf.style(9)
                pdf.cell(WIDTH, 4.5, line.strip(), new_x="LMARGIN", new_y="NEXT")
        return draw

    first, rest = lines[:NOTE_LINES_PER_BLOCK], lines[NOTE_LINES_PER_BLOCK:]

    def start(pdf: _Report) -> None:
        pdf.heading("Radyolog değerlendirmesi")
        when = f"  ({_time_tr(review.get('saved_at'))})" if review else ""
        pdf.style(9, INK, bold=bool(review))
        text = f"{'Önceki çizim' if outdated else 'Çizim'}: {status}{when}" if review else status
        pdf.cell(pdf.get_string_width(text) + 3, 4.8, text)
        pdf.style(7.8, AMBER if outdated else SOFT)
        pdf.multi_cell(210 - MARGIN - pdf.get_x(), 4.8, " ".join(remarks), align="L",
                       new_x="LMARGIN", new_y="NEXT")
        pieces(first)(pdf)

    def signature(pdf: _Report) -> None:
        pdf.ln(6)
        x, y = MARGIN, pdf.get_y()
        for label, width in (("Radyolog (ad soyad)", 78), ("Tarih", 38), ("İmza", 58)):
            pdf.rule(y, x, width, color=INK)
            pdf.set_xy(x, y + 0.8)
            pdf.style(7.5, SOFT)
            pdf.cell(width, 3.6, label)
            x += width + 4
        pdf.set_y(y + 4.6)

    blocks = [Block(start)]
    blocks += [Block(pieces(rest[i:i + NOTE_LINES_PER_BLOCK]), glued=True) for i in range(0, len(rest), NOTE_LINES_PER_BLOCK)]
    return [*blocks, Block(signature)]


# ---- layout ------------------------------------------------------------------------------
GAPS = (4.5, 3.0, 1.8)           # normal space between blocks, and tighter ones if they save a page
MAX_EXTRA_GAP = 4.0


def _paginate(blocks: list[Block], gap: float) -> list[list[Block]]:
    """Fill pages top to bottom; a block that does not fit starts the next page."""
    pages, used = [[]], 0.0
    for block in blocks:
        needed = block.height + (gap if pages[-1] and not block.glued else 0)
        if pages[-1] and (block.starts_page or used + needed > BOTTOM - TOP):
            pages.append([])
            used, needed = 0.0, block.height
        pages[-1].append(block)
        used += needed
    return pages


def _choose_layout(orders: list[list[Block | ImageBlock]], scratch: _Report) -> tuple[list[list[Block]], float]:
    """Fewest pages first, then no half-empty page, then the largest images and the roomier spacing.

    ``orders`` are the accepted reading orders, the preferred one first.
    """
    def measured(block: Block) -> Block:
        scratch.set_y(0)
        block.draw(scratch)
        block.height = scratch.get_y()
        return block

    best = None
    for rank, parts in enumerate(orders):
        choices = [[(w, measured(Block(part.drawer(w)))) for w in part.options()] if isinstance(part, ImageBlock)
                   else [(0.0, measured(part))] for part in parts]
        for combination in itertools.product(*choices):
            for gap in GAPS:
                pages = _paginate([block for _, block in combination], gap)
                emptiest = min(sum(b.height + gap for b in page) for page in pages) / (BOTTOM - TOP)
                score = (-len(pages), round(emptiest, 1), -rank, sum(width**2 for width, _ in combination), gap)
                if best is None or score > best[0]:
                    best = (score, pages, gap)
    return best[1], best[2]


def build_report(case: dict, case_dir: Path, comparison: dict | None = None,
                 change: tuple[dict, Path] | None = None, other: dict | None = None) -> bytes:
    """Build the PDF for a finished case and return it as bytes.

    ``comparison`` is the result of backend.compare.compare_cases; when given, a second
    page shows both studies side by side. ``change`` is (record, folder) of their change map
    (backend.change_maps), if one was made. ``other`` is the second case of the comparison as it was when its numbers
    were taken (default: read from its folder). Fields that old cases do not have are left out.
    """
    case_dir = Path(case_dir)
    case = _clean(case)
    comparison = _clean(comparison)
    scratch = _Report(page_format=(210, 5000))     # one very tall page, only used for measuring
    scratch.measuring = True
    scratch.add_page()

    opening = [_header(case, datetime.now()), _alerts(case), _finding(case), _measurements(case)]
    images, lesions, review = _case_images(case, case_dir), _lesions(case), _review(case, scratch)
    preparation, model = _preparation(case), _model(case)
    if comparison:
        maps = []
        if change:
            record = _clean(change[0])
            maps = [_change(record), _change_images(record, change[1], case_dir.parent)]
        aligned = bool(change) and change[0]["status"] == "done"
        orders = [[*opening, images, lesions, preparation, _comparison_table(comparison, aligned),
                   _comparison_images(case, case_dir, comparison, aligned, _clean(other)), *maps, model, *review]]
    else:
        # If one page is not enough, all text on page 1 and large images on page 2 fills both.
        orders = [[*opening, images, lesions, preparation, model, *review],
                  [*opening, lesions, preparation, model, images, *review]]
    pages, gap = _choose_layout([[part for part in order if part is not None] for order in orders], scratch)

    identity = (f"{case.get('patient') or 'Hasta etiketi yok'} · {_date_tr(case.get('study_date'))} · "
                f"vaka no {case['id']}")
    if case.get("sample"):
        identity = "ÖRNEK VERİ · " + identity
    pdf = _Report((identity, provenance_line(case)), len(pages))
    pdf.set_title("Beyin MR segmentasyon raporu")
    pdf.set_lang("tr")
    for page in pages:
        pdf.add_page()
        gaps = sum(not block.glued for block in page[1:])
        free = BOTTOM - TOP - sum(block.height for block in page) - gap * gaps
        extra = min(MAX_EXTRA_GAP, free / max(gaps, 1))
        y = TOP
        for index, block in enumerate(page):
            if index and not block.glued:
                y += gap + extra
            if block is pages[-1][-1]:
                y = BOTTOM - block.height     # signature lines sit at the foot of the last page
            pdf.set_y(y)
            block.draw(pdf)
            y += block.height
    return bytes(pdf.output())
