"""PDF report for one analysed case (fully local, Turkish, Unicode font)."""

from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path

import nibabel as nib
import numpy as np
from fpdf import FPDF
from PIL import Image

from backend.compare import REGION_TEXT, percent_text, signed
from src.brats.data import brats_labels_to_regions

FONTS = Path(__file__).parent / "assets" / "fonts"

# Same colours as the viewer: label value -> RGB.
LABEL_COLORS = {2: (239, 159, 39), 1: (55, 138, 221), 4: (226, 75, 74)}
LABEL_NAMES = {2: "Ödem", 1: "Nekrotik çekirdek", 4: "Kontrast tutan"}
VERDICT_TEXT = {"ok": "Uygun", "partial": "Kısmen uygun", "wrong": "Hatalı"}

DISCLAIMER = (
    "Bu rapor araştırma amaçlı bir yazılım tarafından otomatik üretilmiştir. Tıbbi cihaz değildir, "
    "tanı ya da tedavi kararı için tek başına kullanılamaz. Ölçümler yapay zekâ modelinin çizdiği "
    "sınırlara dayanır ve hatalı olabilir; tüm bulgular bir radyoloji uzmanı tarafından doğrulanmalıdır."
)


def render_key_slice(case_dir: Path, with_overlay: bool = True) -> Image.Image:
    """Axial FLAIR slice with the largest tumour area, in radiological display.

    Radiological convention: you look at the patient from their feet, so the
    patient's right is on the left of the picture.
    """
    # Reorienting both volumes to RAS makes the display code independent of how the file was stored.
    flair = nib.as_closest_canonical(nib.load(case_dir / "flair.nii.gz"))
    seg = nib.as_closest_canonical(nib.load(case_dir / "seg.nii.gz"))
    volume = np.asarray(flair.dataobj, dtype=np.float32)
    labels = np.asarray(seg.dataobj).astype(np.uint8)

    areas = brats_labels_to_regions(labels)[1].sum(axis=(0, 1))
    k = int(np.argmax(areas)) if areas.any() else volume.shape[2] // 2

    def to_display(plane: np.ndarray) -> np.ndarray:
        # plane[i, j]: i grows to patient Right, j to Anterior. Rotate so anterior is up,
        # then mirror so patient Right ends up on the picture's left.
        return np.fliplr(np.rot90(plane))

    plane = to_display(volume[:, :, k])
    brain = plane[plane > 0]
    low, high = (np.percentile(brain, [1, 99]) if brain.size else (0.0, 1.0))
    gray = np.clip((plane - low) / max(high - low, 1e-6), 0, 1)
    rgb = np.repeat((gray * 255).astype(np.uint8)[:, :, None], 3, axis=2).astype(np.float32)

    if with_overlay:
        mask = to_display(labels[:, :, k])
        for label, color in LABEL_COLORS.items():
            where = mask == label
            rgb[where] = 0.5 * rgb[where] + 0.5 * np.array(color, dtype=np.float32)

    image = Image.fromarray(rgb.astype(np.uint8))
    scale = max(1, round(480 / max(image.size)))
    return image.resize((image.width * scale, image.height * scale), Image.NEAREST)


class _Report(FPDF):
    def footer(self) -> None:
        self.set_y(-12)
        self.set_font("DejaVu", "", 7)
        self.set_text_color(130, 130, 130)
        self.cell(0, 5, f"NeuraScan · yerelde üretildi · sayfa {self.page_no()}", align="C")


def _num(value: float, digits: int = 1) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def _comparison_section(pdf: FPDF, comparison: dict, heading, width: float) -> None:
    """Follow-up table: earlier vs later volume per region, change and percent."""
    earlier, later = comparison["earlier"], comparison["later"]
    heading("Önceki çalışmayla karşılaştırma")
    interval = f"  ·  aralık {comparison['days']} gün" if comparison["days"] is not None else ""
    pdf.multi_cell(width, 5, f"Önceki: {earlier['name']} ({_date_tr(earlier['study_date'])})  →  "
                   f"Bu çalışma: {later['name']} ({_date_tr(later['study_date'])}){interval}",
                   new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1)
    columns = (52, 28, 28, 30, 24)
    pdf.set_font("DejaVu", "B", 8.5)
    for w, text in zip(columns, ("Bölge", "Önceki cm³", "Sonraki cm³", "Değişim cm³", "Yüzde")):
        pdf.cell(w, 5.5, text)
    pdf.ln()
    pdf.set_font("DejaVu", "", 9.5)
    for region in ("WT", "TC", "ET"):
        v = comparison["volumes_cm3"][region]
        for w, text in zip(columns, (REGION_TEXT[region].capitalize(), _num(v["before"]), _num(v["after"]),
                                     signed(v["change"]), percent_text(v))):
            pdf.cell(w, 5.5, text)
        pdf.ln()
    d = comparison["diameters_mm"]
    if d["change"]:
        pdf.cell(52, 5.5, "En geniş aksiyel çap")
        pdf.cell(0, 5.5, f"{_num(d['before']['long'], 0)} × {_num(d['before']['short'], 0)} → "
                         f"{_num(d['after']['long'], 0)} × {_num(d['after']['short'], 0)} mm "
                         f"(uzun {signed(d['change']['long'], 0)}, kısa {signed(d['change']['short'], 0)} mm)",
                 new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1)
    pdf.multi_cell(width, 5, comparison["sentence"], new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("DejaVu", "", 8)
    pdf.set_text_color(90, 90, 90)
    note = comparison["note"]
    if not comparison["same_model"]:
        note += " İki çalışma farklı model dosyalarıyla analiz edildi; farkın bir kısmı modelden gelebilir."
    pdf.multi_cell(width, 4.5, note, new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("DejaVu", "", 9.5)
    pdf.set_text_color(45, 45, 45)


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


def _date_tr(iso: str | None) -> str:
    """"2026-03-05" -> "05.03.2026"; missing -> "tarih yok"."""
    return datetime.fromisoformat(iso).strftime("%d.%m.%Y") if iso else "tarih yok"


def build_report(case: dict, case_dir: Path, comparison: dict | None = None) -> bytes:
    """Build the PDF for a finished case and return it as bytes.

    ``comparison`` is the result of backend.compare.compare_cases; when given,
    a follow-up section is added after the measurements.
    """
    pdf = _Report(format="A4")
    pdf.add_font("DejaVu", "", str(FONTS / "DejaVuSans.ttf"))
    pdf.add_font("DejaVu", "B", str(FONTS / "DejaVuSans-Bold.ttf"))
    pdf.set_auto_page_break(True, margin=16)
    pdf.set_margins(16, 16, 16)
    pdf.add_page()
    width = pdf.w - 32

    def heading(text: str) -> None:
        pdf.ln(3)
        pdf.set_font("DejaVu", "B", 10)
        pdf.set_text_color(20, 20, 20)
        pdf.cell(0, 6, text, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("DejaVu", "", 9.5)
        pdf.set_text_color(45, 45, 45)

    pdf.set_font("DejaVu", "B", 15)
    pdf.cell(0, 8, "Beyin MR segmentasyon raporu", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("DejaVu", "", 9)
    pdf.set_text_color(90, 90, 90)
    pdf.cell(0, 5, f"{case['name']}  ·  vaka no {case['id']}", new_x="LMARGIN", new_y="NEXT")
    if case.get("patient") or case.get("study_date"):
        pdf.cell(0, 5, f"Hasta: {case.get('patient') or '-'}  ·  çalışma tarihi: {_date_tr(case.get('study_date'))}",
                 new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 5, f"Rapor tarihi: {datetime.now():%d.%m.%Y %H:%M}", new_x="LMARGIN", new_y="NEXT")

    model = case.get("model") or {}
    if model.get("is_demo"):
        pdf.ln(2)
        pdf.set_fill_color(253, 236, 236)
        pdf.set_text_color(150, 30, 30)
        pdf.set_font("DejaVu", "B", 9)
        pdf.multi_cell(width, 5, "DEMO MODEL: Bu sonuç sahte veriyle eğitilmiş deneme modelinden gelmiştir. "
                       "Hiçbir tıbbi anlamı yoktur.", fill=True, new_x="LMARGIN", new_y="NEXT")

    warnings = case.get("warnings") or []
    if warnings:
        heading("Girdi uyarıları")
        pdf.set_text_color(130, 80, 0)
        for warning in warnings:
            prefix = "ÖNEMLİ: " if warning["level"] == "strong" else ""
            pdf.multi_cell(width, 5, f"• {prefix}{warning['message']}", new_x="LMARGIN", new_y="NEXT")

    heading("Bulgu özeti")
    pdf.multi_cell(width, 5, case["summary"], new_x="LMARGIN", new_y="NEXT")

    analysis = case["analysis"]
    heading("Ölçümler")
    volumes = analysis["volumes_cm3"]
    rows = [
        ("Tüm tümör (WT)", f"{_num(volumes['WT'])} cm³"),
        ("Tümör çekirdeği (TC)", f"{_num(volumes['TC'])} cm³"),
        ("Kontrast tutan (ET)", f"{_num(volumes['ET'])} cm³"),
    ]
    if analysis["has_tumor"]:
        d = analysis["diameters_mm"]
        rows += [
            ("En geniş aksiyel çap", f"{_num(d['long'], 0)} × {_num(d['short'], 0)} mm "
                                     f"(kesit {d['slice_index'] + 1}/{d['num_slices']})"),
            ("Taraf (yaklaşık)", "Sol" if analysis["side"] == "left" else "Sağ"),
            ("Orta hat (yaklaşık)", "Geçiyor" if analysis["crosses_midline"] else "Geçmiyor"),
        ]
    for label, value in rows:
        pdf.cell(60, 5.5, label)
        pdf.cell(0, 5.5, value, new_x="LMARGIN", new_y="NEXT")

    if comparison:
        _comparison_section(pdf, comparison, heading, width)

    heading("En büyük aksiyel kesit (FLAIR)")
    y = pdf.get_y() + 1
    image_width = (width - 6) / 2
    for column, overlay in enumerate((False, True)):
        buffer = io.BytesIO()
        render_key_slice(case_dir, with_overlay=overlay).save(buffer, format="PNG")
        buffer.seek(0)
        pdf.image(buffer, x=16 + column * (image_width + 6), y=y, w=image_width)
    pdf.set_y(y + image_width + 2)
    pdf.set_font("DejaVu", "", 8)
    pdf.set_text_color(90, 90, 90)
    legend = "   ".join(f"■ {name}" for name in LABEL_NAMES.values())
    pdf.cell(0, 4.5, f"Radyolojik gösterim: hastanın sağı görüntünün solunda.   Sağdaki görüntüde: {legend}",
             new_x="LMARGIN", new_y="NEXT")

    heading("Model")
    line = f"3D SegResNet · {model.get('name') or 'bilinmiyor'}"
    if model.get("epoch"):
        line += f" · epoch {model['epoch']}"
    pdf.multi_cell(width, 5, line, new_x="LMARGIN", new_y="NEXT")
    dice = model.get("test_dice")
    if dice:
        pdf.multi_cell(width, 5, f"Ayrılmış {model.get('test_cases') or '?'} test hastasında ortalama Dice: "
                       f"WT {_num(dice['WT'], 2)} · TC {_num(dice['TC'], 2)} · ET {_num(dice['ET'], 2)}",
                       new_x="LMARGIN", new_y="NEXT")
        hd95 = hd95_line(model.get("test_hd95"))
        if hd95:
            pdf.multi_cell(width, 5, f"{hd95} (sınırlar arası uzaklık, düşük iyi)", new_x="LMARGIN", new_y="NEXT")
    else:
        pdf.multi_cell(width, 5, "Bu modelin test başarısı ölçülmemiştir.", new_x="LMARGIN", new_y="NEXT")
    pdf.multi_cell(width, 5, "Model yalnızca glioma vakalarıyla (BraTS) eğitilmiştir; başka patolojileri tanımaz.",
                   new_x="LMARGIN", new_y="NEXT")

    heading("Radyolog değerlendirmesi")
    review = case.get("review")
    if review:
        pdf.multi_cell(width, 5, f"Segmentasyon: {VERDICT_TEXT.get(review['verdict'], review['verdict'])}",
                       new_x="LMARGIN", new_y="NEXT")
        if review.get("note"):
            pdf.multi_cell(width, 5, f"Not: {review['note']}", new_x="LMARGIN", new_y="NEXT")
    else:
        pdf.multi_cell(width, 5, "Henüz değerlendirilmedi.", new_x="LMARGIN", new_y="NEXT")

    pdf.ln(4)
    pdf.set_font("DejaVu", "", 7.5)
    pdf.set_text_color(110, 110, 110)
    pdf.multi_cell(width, 4, DISCLAIMER, new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())
