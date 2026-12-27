"""Guess which series is the FLAIR, T1, T1 with contrast and T2 of a study.

Two independent sources are read: how the images were made (repetition, echo
and inversion time) and what the technician called them. When they contradict
each other, or neither says enough, the role stays empty and the person
chooses: a wrong sequence would give a wrong mask that still looks plausible.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from src.prep.dicom import Series
from src.prep.errors import PrepError

ROLES = ("flair", "t1", "t1ce", "t2")        # same names and order as src.brats.data.MODALITIES
NAMES = {"flair": "FLAIR", "t1": "T1", "t1ce": "kontrastlı T1", "t2": "T2"}

# A brain is about 13 cm high; a series that covers less misses a part of it.
MIN_COVERAGE_MM = 110.0

_FOLD = str.maketrans("ığüşöçİĞÜŞÖÇ", "igusocIGUSOC")
_NOT_ANATOMY = re.compile(
    r"\b(adc|eadc|dwi|dti|diff\w*|trace\w*|tensor|ep2d\w*|epi|perf\w*|perfuzyon|dsc|dce|asl|pcasl|bold|fmri|resting|"
    r"swi|swan|venobold|t2 ?star|hemo|mip|mnip|minip|tof|angio\w*|mra|mrv|venog\w*|anjiyo\w*|loc|locali[sz]er|scout|"
    r"survey|3 ?plane|phase|pha|spectro\w*|svs|csi|fa|cbv|cbf|mtt|ttp|tmax|sub|subtr\w*|cikarma|stir|\w*ciss\w*|ci3d\w*|"
    r"fiesta|drive|map|mp2rage|calib\w*|asset|fieldmap|b ?(500|1000|1500|2000))\b|t2\*|t2 ?\*|\bt2w? ?(gre|ffe)\b|\bgre t2\b")
_NOT_ANATOMY_TYPES = {
    "ADC", "EADC", "FA", "TRACE", "TRACEW", "DIFFUSION", "TENSOR", "PERFUSION", "CBV", "RCBV", "CBF", "MTT", "TTP", "TMAX",
    "LOCALIZER", "MIP", "MNIP", "MIN IP", "PROJECTION IMAGE", "P", "PHASE", "PHASE MAP", "SUBTRACTION", "SUB", "SUBTRACT",
    "SCREEN SAVE", "SCREENSAVE", "FAT", "FMRI", "ASL", "T1 MAP", "T2 MAP", "T2_STAR", "VELOCITY",
}
_OTHER_BODY = re.compile(r"SPINE|KNEE|SHOULDER|ABDOMEN|PELVIS|BREAST|HIP|ANKLE|FOOT|HAND|WRIST|HEART|LIVER|PROSTATE|CHEST")
_BEFORE = re.compile(
    r"\b((pre|non|without|w ?o|no|un)[ -]?(iv )?(contrast\w*|gd|gad\w*|enhanced|kontrast)|pre|without|w ?o|"
    r"kontrastsiz|kontrast oncesi|oncesi|nativ|native|kontrast\w* (yok\w*|degil|verilme\w*|almadan))\b|"
    r"\b(c|ce|gd|k|km)(-(?!\w)| -$)")         # "GD-" is without, "GD - SAG" is only a dash
_BOTH = re.compile(r"\bw(ith)?\b ?(&|\+|and|ve)? ?\bw ?(o|ithout)\b|w&w ?o")
_AFTER = re.compile(
    r"\b(post\w*|gd|gad\w*|ce|t1ce|t1c|t1gd|km|ikm|ivkm|kontrastli|kontrast sonrasi|sonrasi|sonra|contrast|enhanced|"
    r"with contrast|kontrast)\b|\+ ?(c|gd|k|km)\b|\bc ?\+")


def _words(series: Series) -> str:
    text = f"{series.description} {series.protocol}".translate(_FOLD).lower()
    text = re.sub(r"\s+", " ", re.sub(r"[_/:.,()\[\]]", " ", text)).strip()
    return re.sub(r"\b(pre|post)[ -]?op\w*", " ", text)      # before / after surgery says nothing about contrast


# ---- file names ------------------------------------------------------------------------
# The browser uses the same rules for four prepared files (frontend/format.js); tests/sequence_names.json checks both.
_NOT_A_SCAN_NAME = re.compile(r"\b(seg\w*|\w*mask(?!ed)\w*|label\w*|star|gre|ffe|swi|swan|adc|dwi|map|perf\w*|subtr\w*|cikarma)\b")
_AFTER_SHORT = re.compile(r"\bt1 (w )?c\b|\bk ?\+")


def role_from_name(name: str) -> str | None:
    """The sequence a file name states ("BraTS_001_t1ce.nii.gz" -> "t1ce"), or None when it says none or two."""
    text = re.sub(r"\.nii(\.gz)?$", "", name.translate(_FOLD), flags=re.IGNORECASE)
    text = re.sub(r"([a-z])(T[12])", r"\1 \2", text).lower()              # "SagT1" -> "sag t1"
    text = re.sub(r"[_/:.,()\[\]\s]+|-(?=\w)", " ", text)               # "c-" keeps its minus: without contrast
    text = re.sub(r"\b(t[12])(?=[a-z])", r"\1 ", text)                    # "t1ce" -> "t1 ce", "t2f" -> "t2 f"
    text = re.sub(r"\b(pre|post)[ -]?op\w*", " ", text)
    if _NOT_A_SCAN_NAME.search(text):
        return None
    if re.search(r"\bt2 f\b", text):
        return "flair"
    role = _by_name(text)
    if role != "t1":
        return role
    before = bool(_BEFORE.search(text))
    rest = _BEFORE.sub(" ", text)
    after = bool(_AFTER.search(rest) or _AFTER_SHORT.search(rest))
    return None if before and after else "t1ce" if after else "t1"


# ---- weighting ---------------------------------------------------------------------------
def _by_timing(s: Series) -> str | None:
    """Weighting that follows from the scan times: "flair", "t1", "t2" or None (cannot tell)."""
    if s.te is None or s.tr is None:
        return None
    if s.ti is not None and s.ti >= 1400 and s.tr >= 4000 and s.te >= 60:
        return "flair"                                  # fluid is nulled, long echo
    if s.ti is not None and 60 <= s.ti <= 300:
        return None                                     # STIR: fat is nulled, none of the four
    if s.te <= 35 and (s.tr <= 1000 or (s.ti is not None and 300 < s.ti < 1400 and s.tr <= 3500)):
        return "t1"                                     # spin echo, gradient echo or MPRAGE
    # A FLAIR whose inversion time was lost in export has the times of a T2; a very long TR or an inversion pulse gives it away.
    if s.te >= 65 and 1800 <= s.tr < 7000 and s.ti is None and "IR" not in s.scanning_sequence:
        return "t2"
    return None


def _by_name(words: str) -> str | None:
    found = set()
    t1_flair = re.search(r"\bt1w?\b.*\bflair\b|\bflair\b.*\bt1w?\b", words)
    if t1_flair:
        return "t1"                                     # "T1 FLAIR" is a T1 image despite the name
    if re.search(r"flair|dark ?fluid|\btirm\b", words):
        return "flair"                                  # often written "T2 FLAIR"
    if re.search(r"\bt1(?!\d)|mp ?rage|bravo|\bspgr\b|\bvibe\b|\btfl\b|\bfspgr\b", words):
        found.add("t1")
    if re.search(r"\bt2(?!\d)", words):
        found.add("t2")
    return found.pop() if len(found) == 1 else None


def _weighting(s: Series) -> tuple[str | None, str]:
    """("flair" | "t1" | "t2" | None, the reason in Turkish)."""
    words = _words(s)
    if s.problem:
        return None, s.problem
    if _NOT_ANATOMY.search(words) or _NOT_ANATOMY_TYPES & set(s.image_type) or (s.b_value or 0) > 0 \
            or "EP" in s.scanning_sequence:
        return None, "Türetilmiş ya da işlevsel görüntü (difüzyon, perfüzyon, anjiyografi vb.)."
    if _OTHER_BODY.search(s.body_part):
        return None, "Başka bir vücut bölgesi olarak kaydedilmiş."
    timing, name = _by_timing(s), _by_name(words)
    if name == "t2" and timing is None and "IR" in s.scanning_sequence:
        return None, "Adı T2 diyor ama ters çevirme darbesi (IR) kullanılmış; FLAIR ya da STIR olabilir."
    if timing and name and timing != name:
        return None, "Çekim süreleri ile seri adı birbirini tutmuyor."
    if timing:
        ti = f", TI {s.ti:g}" if s.ti else ""
        return timing, f"Çekim süreleri (TR {s.tr:g}, TE {s.te:g}{ti} ms)" + (" ve seri adı" if name else "")
    if name:
        return name, "Seri adı (dosyada çekim süreleri yok ya da ayırt edici değil)"
    return None, "Ne çekim süreleri ne de seri adı ağırlığı belli ediyor."


def _contrast(s: Series, others: Sequence[Series]) -> tuple[bool | None, str]:
    """(True after contrast, False before, None unknown; reason) for a T1 series."""
    words = _words(s)
    before = bool(_BEFORE.search(words))
    after = bool(_AFTER.search(_BEFORE.sub(" ", words)))
    if _BOTH.search(words) or (before and after):
        return None, "adında hem kontrast öncesi hem sonrası geçiyor"
    if before and s.contrast_agent:
        return None, "adı kontrast öncesi diyor ama dosyada kontrast madde yazılı"
    if after or s.contrast_agent:
        return True, "kontrast madde dosyada yazılı" if s.contrast_agent else "adı kontrast sonrası diyor"
    if before:
        return False, "adı kontrast öncesi diyor"
    # The field is often simply left empty. It only means "no contrast" where it is filled in elsewhere.
    if any(o.contrast_agent for o in others):
        return False, "kontrast madde öteki serilerde yazılı, bunda değil"
    return None, "kontrast verilip verilmediği dosyada yazmıyor"


def _covers(s: Series) -> bool:
    if s.plane == "axial":
        return s.num_slices * s.slice_spacing >= MIN_COVERAGE_MM
    return max(s.rows * s.pixel_spacing[0], s.columns * s.pixel_spacing[1]) >= MIN_COVERAGE_MM \
        and s.num_slices * s.slice_spacing >= MIN_COVERAGE_MM


def _rank(s: Series) -> tuple:
    """Best series of one role first: covers the head, complete, thin slices, later repeat."""
    coarsest = max(s.slice_spacing, *s.pixel_spacing)
    return (not _covers(s), s.missing_slices > 0, round(coarsest, 1), s.plane != "axial", -(s.number or 0))


def studies(series: Sequence[Series]) -> dict[tuple[int, str], list[Series]]:
    """Group series by (patient counter, study date): one entry per visit."""
    visits: dict[tuple[int, str], list[Series]] = {}
    for s in series:
        visits.setdefault((s.subject, s.study_date), []).append(s)
    return dict(sorted(visits.items()))


def guess_roles(series: Sequence[Series]) -> dict:
    """Guess the four roles for the series of ONE visit (see ``studies``).

    Returns ``{"flair": Series|None, "t1": .., "t1ce": .., "t2": ..,
    "reasons": {role: Turkish sentence}, "candidates": {role: [Series, best first]}}``.
    """
    if len(studies(series)) > 1:
        raise PrepError("several_visits", "Klasörde birden çok çekim tarihi ya da hasta var; önce birini seç.")
    candidates: dict[str, list[Series]] = {role: [] for role in ROLES}
    why: dict[str, str] = {}
    unsure: list[str] = []
    for s in series:
        weighting, reason = _weighting(s)
        why[s.key] = reason
        if weighting == "t1":
            contrast, more = _contrast(s, [o for o in series if o is not s])
            why[s.key] = f"{reason}; {more}"
            if contrast is None:
                unsure.append(more)
                continue
            weighting = "t1ce" if contrast else "t1"
        if weighting:
            candidates[weighting].append(s)

    result: dict = {"reasons": {}, "candidates": candidates}
    for role in ROLES:
        candidates[role].sort(key=_rank)
        best = candidates[role][0] if candidates[role] else None
        result[role] = best
        if best is None:
            result["reasons"][role] = f"{NAMES[role]} bulunamadı."
            if role in ("t1", "t1ce") and unsure:
                result["reasons"][role] = f"T1 serisi var ama {unsure[0]}; kendin seç."
            continue
        text = f"{why[best.key]}."
        if len(candidates[role]) > 1:
            text += f" {len(candidates[role])} aday arasından en ince kesitli ve beyni kaplayanı seçildi."
        if not _covers(best):
            text += " Dikkat: seri beynin tamamını kaplamayabilir."
        result["reasons"][role] = text
    return result
