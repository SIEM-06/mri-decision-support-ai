"""Follow-up comparison: the measurements of two finished cases side by side.

Only numbers that were measured on each scan are compared. The two scans are
not registered (aligned) to each other, so nothing here says *where* the
tumour changed; no response category (RANO etc.) is derived either.

A case the radiologist corrected is compared with the corrected numbers (see
effective.py). ``cautions`` lists reasons to doubt that a difference is real.

Percent change uses the earlier scan as the baseline:
    percent = (after - before) / before × 100
If the earlier volume is 0 there is no baseline, so percent is None and
``note`` is "yeni" (a region that appears) or "yok" (zero in both scans).
"""

from __future__ import annotations

from datetime import date

from backend.effective import effective_analysis, measurement_source
from src.brats.data import REGIONS
from src.brats.numbers import tr_number, tr_volume

NOT_REGISTERED_NOTE = (
    "İki çekim birbirine hizalanmadı (registrasyon yok). Yalnızca her çekimde ayrı ayrı yapılan "
    "ölçümler karşılaştırılır; değişimin yeri ya da yanıt kategorisi çıkarılmaz."
)
REGION_TEXT = {"WT": "tüm tümör", "TC": "çekirdek", "ET": "kontrast tutan"}
SIDE_TEXT = {"left": "sol", "right": "sağ"}

# Below this, a volume difference may be the model and not the patient. These are NOT clinical
# cut-offs. Reason for the numbers: mirrored copies of one and the same scan already gave volumes
# that differed by up to 23 % (whole tumour) and 33 % (core and enhancing, MSD case BRATS_214), so
# each limit is just above variation we have actually seen in a handful of cases. A larger change
# can still be model error, and a smaller one can still be real.
SMALL_CHANGE_PERCENT = {"WT": 25.0, "TC": 35.0, "ET": 35.0}
# Differences below 0.1 cm³ are the size of the "specks" that analysis.py does not list as foci either.
SMALL_CHANGE_CM3 = 0.1


class CompareError(ValueError):
    """The two cases cannot be compared; the message is shown to the user."""


def signed(value: float, digits: int = 1) -> str:
    """+1,2 / −1,2 with a real minus sign (easier to read than a hyphen)."""
    text = tr_number(abs(value), digits)
    if not text.strip("0,"):        # rounds to zero: no sign
        return text
    return ("+" if value > 0 else "−") + text


def percent_text(region: dict) -> str:
    """"−%20", "+%5", "yeni", or "—" (zero in both)."""
    if region["percent"] is None:
        return "yeni" if region["note"] == "yeni" else "—"
    text = tr_number(abs(region["percent"]), 0)
    sign = "" if text == "0" else ("+" if region["percent"] > 0 else "−")
    return f"{sign}%{text}"


def _volume_change(before: float, after: float) -> dict:
    if before > 0:
        percent, note = (after - before) / before * 100.0, None
    else:
        percent, note = None, ("yeni" if after > 0 else "yok")
    return {"before": before, "after": after, "change": after - before, "percent": percent, "note": note}


def _diameter_change(first: dict, second: dict) -> dict:
    """Largest axial diameters (long, short) in each scan and their difference in mm.

    Analyses without "lesions" were saved when the diameter still spanned all
    foci together. Next to a newer one that is a different measurement, so no
    difference is given.
    """
    a, b = first["diameters_mm"], second["diameters_mm"]
    same_rule = ("lesions" in first) == ("lesions" in second)
    before = {"long": a["long"], "short": a["short"]} if a else None
    after = {"long": b["long"], "short": b["short"]} if b else None
    change = ({k: after[k] - before[k] for k in ("long", "short")} if before and after and same_rule else None)
    return {"before": before, "after": after, "change": change}


def _days_between(a: dict, b: dict) -> int | None:
    if not (a.get("study_date") and b.get("study_date")):
        return None
    return (date.fromisoformat(b["study_date"]) - date.fromisoformat(a["study_date"])).days


def _side(case: dict) -> dict:
    """What the comparison shows about each case (no measurements)."""
    return {k: case.get(k) for k in ("id", "name", "patient", "study_date")} | {
        "model": (case.get("model") or {}).get("name"),
        "source": measurement_source(case),
    }


def _same_model(a: dict, b: dict) -> bool | None:
    """Were both scans segmented by the same weights? None when that cannot be known.

    The digest of the weights decides. Old cases have none, and every trained
    model is called best_model.pt, so an equal name proves nothing there.
    """
    sha_a, sha_b = ((c.get("provenance") or {}).get("model_sha256") for c in (a, b))
    if sha_a and sha_b:
        return sha_a == sha_b
    name_a, name_b = _side(a)["model"], _side(b)["model"]
    return False if name_a and name_b and name_a != name_b else None


def _is_small(name: str, region: dict) -> bool:
    if region["change"] == 0:
        return False
    percent = region["percent"]
    return abs(region["change"]) < SMALL_CHANGE_CM3 or (percent is not None and abs(percent) < SMALL_CHANGE_PERCENT[name])


def _cautions(earlier: dict, later: dict, volumes: dict, same_model: bool | None) -> list[dict]:
    """Reasons to be careful with this comparison, as {code, message}."""
    cautions = []

    def add(code: str, message: str) -> None:
        cautions.append({"code": code, "message": message})

    # Nothing stops the user from picking two different people. The screen shows the same two texts.
    patients = earlier.get("patient"), later.get("patient")
    if not all(patients):
        add("patient_unknown", "Hasta etiketi eksik. Çekimlerin aynı hastaya ait olduğunu kontrol et.")
    elif patients[0] != patients[1]:
        add("patient_differs", "Hasta etiketleri farklı. Çekimler aynı hastaya ait olmayabilir.")

    before, after = (effective_analysis(c).get("side") for c in (earlier, later))
    if before and after and before != after:
        add("side_changed",
            f"En büyük odak önceki çalışmada {SIDE_TEXT[before]}, sonrakinde {SIDE_TEXT[after]} tarafta (yaklaşık). "
            "Aynı hastanın çekimleri olduğunu ve karşılaştırılan odağın aynı olduğunu kontrol et.")

    sources = {measurement_source(earlier), measurement_source(later)}
    if len(sources) == 2:
        add("source_differs",
            "Bir çalışmanın ölçümü elle düzeltmeden, diğerininki modelden geliyor. "
            "Farkın bir kısmı çizim yönteminden kaynaklanabilir.")
    # The model only matters when at least one of the two masks is the model's own.
    if "model" in sources:
        if same_model is False:
            add("model_differs", "İki çalışma farklı modellerle analiz edildi; farkın bir kısmı modelden kaynaklanabilir. "
                "Eski modeller (3.2 sürümünden önce) kontrast tutmayan tümörü çekirdeğe katıyordu; yeni model katmaz. "
                "Çekirdek farkına güvenme: eski çekimi yeni vaka olarak yeniden yükleyip analiz et.")
        small = [REGION_TEXT[r] for r in ("WT", "TC", "ET") if _is_small(r, volumes[r])]
        if small:
            add("small_change",
                f"Küçük fark: {', '.join(small)} (sınır: tüm tümörde %{tr_number(SMALL_CHANGE_PERCENT['WT'], 0)}, "
                f"diğer bölgelerde %{tr_number(SMALL_CHANGE_PERCENT['ET'], 0)} ya da {tr_number(SMALL_CHANGE_CM3)} cm³). "
                "Model aynı çekimin ayna görüntüsünde bile bu kadar farklı ölçebiliyor; değişim gerçek olmayabilir. "
                "Bu sınırlar klinik bir eşik değildir.")
    return cautions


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

    a, b = effective_analysis(earlier), effective_analysis(later)
    volumes = {r: _volume_change(a["volumes_cm3"][r], b["volumes_cm3"][r]) for r in REGIONS}
    same_model = _same_model(earlier, later)
    result = {
        "earlier": _side(earlier),
        "later": _side(later),
        "days": days,
        "volumes_cm3": volumes,
        "diameters_mm": _diameter_change(a, b),
        "same_model": same_model,
        "cautions": _cautions(earlier, later, volumes, same_model),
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
    return f"{label} {tr_volume(region['before'])} → {tr_volume(region['after'])} cm³ ({percent_text(region)})"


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
    if d["change"]:
        sentence += (f" En geniş aksiyel çap {tr_number(d['before']['long'], 0)} × {tr_number(d['before']['short'], 0)} → "
                     f"{tr_number(d['after']['long'], 0)} × {tr_number(d['after']['short'], 0)} mm.")
    return sentence
