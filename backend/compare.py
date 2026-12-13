"""Follow-up comparison: the measurements of two finished cases side by side.

Only numbers that were measured on each scan are compared. The two scans are
not registered (aligned) to each other, so nothing here says *where* the
tumour changed; no response category (RANO etc.) is derived either.

Percent change uses the earlier scan as the baseline:
    percent = (after - before) / before × 100
If the earlier volume is 0 there is no baseline, so percent is None and
``note`` is "yeni" (a region that appears) or "yok" (zero in both scans).
"""

from __future__ import annotations

from datetime import date

from src.brats.data import REGIONS

NOT_REGISTERED_NOTE = (
    "İki çekim birbirine hizalanmadı (registrasyon yok). Yalnızca her çekimde ayrı ayrı yapılan "
    "ölçümler karşılaştırılır; değişimin yeri ya da yanıt kategorisi çıkarılmaz."
)
REGION_TEXT = {"WT": "tüm tümör", "TC": "çekirdek", "ET": "kontrast tutan"}


class CompareError(ValueError):
    """The two cases cannot be compared; the message is shown to the user."""


def _tr(value: float, digits: int = 1) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def signed(value: float, digits: int = 1) -> str:
    """+1,2 / −1,2 with a real minus sign (easier to read than a hyphen)."""
    text = _tr(abs(value), digits)
    if round(value, digits) == 0:
        return text
    return ("+" if value > 0 else "−") + text


def percent_text(region: dict) -> str:
    """"−%20", "+%5", "yeni", or "—" (zero in both)."""
    if region["percent"] is None:
        return "yeni" if region["note"] == "yeni" else "—"
    pct = round(region["percent"])
    sign = "" if pct == 0 else ("+" if pct > 0 else "−")
    return f"{sign}%{abs(pct)}"


def _volume_change(before: float, after: float) -> dict:
    if before > 0:
        percent, note = (after - before) / before * 100.0, None
    else:
        percent, note = None, ("yeni" if after > 0 else "yok")
    return {"before": before, "after": after, "change": after - before, "percent": percent, "note": note}


def _diameter_change(a: dict | None, b: dict | None) -> dict:
    """Largest axial diameters (long, short) in each scan and their difference in mm."""
    before = {"long": a["long"], "short": a["short"]} if a else None
    after = {"long": b["long"], "short": b["short"]} if b else None
    change = ({k: after[k] - before[k] for k in ("long", "short")} if before and after else None)
    return {"before": before, "after": after, "change": change}


def _days_between(a: dict, b: dict) -> int | None:
    if not (a.get("study_date") and b.get("study_date")):
        return None
    return (date.fromisoformat(b["study_date"]) - date.fromisoformat(a["study_date"])).days


def _side(case: dict) -> dict:
    """What the comparison shows about each case (no measurements)."""
    return {k: case.get(k) for k in ("id", "name", "patient", "study_date")} | {
        "model": (case.get("model") or {}).get("name")
    }


def compare_cases(earlier: dict, later: dict) -> dict:
    """Compare two finished cases. ``earlier`` is the baseline."""
    for case in (earlier, later):
        if case.get("status") != "done":
            raise CompareError(f"\"{case['name']}\" vakasının analizi tamamlanmamış; karşılaştırılamaz.")
    if earlier["id"] == later["id"]:
        raise CompareError("Bir vaka kendisiyle karşılaştırılamaz.")
    days = _days_between(earlier, later)
    if days is not None and days < 0:
        raise CompareError("Önceki çalışmanın tarihi sonrakinden yeni. Sırayı değiştir.")

    va, vb = earlier["analysis"]["volumes_cm3"], later["analysis"]["volumes_cm3"]
    result = {
        "earlier": _side(earlier),
        "later": _side(later),
        "days": days,
        "volumes_cm3": {r: _volume_change(va[r], vb[r]) for r in REGIONS},
        "diameters_mm": _diameter_change(earlier["analysis"]["diameters_mm"], later["analysis"]["diameters_mm"]),
        "same_model": _side(earlier)["model"] == _side(later)["model"],
        "note": NOT_REGISTERED_NOTE,
    }
    result["sentence"] = compare_sentence(result)
    return result


def order_pair(current: dict, other: dict) -> tuple[dict, dict]:
    """(earlier, later) when the user compares the open case with another one.

    With both study dates known, the dates decide. Otherwise the other case is
    taken as the earlier study (the usual question: "what changed since then?").
    The UI uses the same rule, so screen and PDF always agree.
    """
    if current.get("study_date") and other.get("study_date") and current["study_date"] < other["study_date"]:
        return current, other
    return other, current


def _region_phrase(label: str, region: dict) -> str:
    if region["note"] == "yok":
        return f"{label} iki çalışmada da işaretlenmedi"
    return f"{label} {_tr(region['before'])} → {_tr(region['after'])} cm³ ({percent_text(region)})"


def compare_sentence(result: dict) -> str:
    """One fixed-template Turkish sentence built only from the compared numbers.

    "Önceki çalışmaya göre (42 gün) tüm tümör hacmi 12,3 → 9,8 cm³ (−%20); ..."
    """
    interval = f" ({result['days']} gün)" if result["days"] is not None else ""
    v = result["volumes_cm3"]
    parts = [_region_phrase("tüm tümör hacmi", v["WT"])]
    parts += [_region_phrase(REGION_TEXT[r], v[r]) for r in ("TC", "ET")]
    sentence = f"Önceki çalışmaya göre{interval} " + "; ".join(parts) + "."

    d = result["diameters_mm"]
    if d["before"] and d["after"]:
        sentence += (f" En geniş aksiyel çap {_tr(d['before']['long'], 0)} × {_tr(d['before']['short'], 0)} → "
                     f"{_tr(d['after']['long'], 0)} × {_tr(d['after']['short'], 0)} mm.")
    return sentence
