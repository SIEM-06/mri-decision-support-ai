"""Write a Turkish model card (docs/MODEL_KARTI.md) from real result files.

    python -m src.brats.model_card --summary runs/segresnet/eval/test_summary.json \
        --history runs/segresnet/history.json --out docs/MODEL_KARTI.md

A model card is a one-page "label" for a trained model: what data it saw,
how it was tested, how well it did, and what it must not be used for.

Every number in the card is copied from the files given here. If a file is
missing or does not contain a value, the card says so (or the command
refuses to run). It never fills in a number from anywhere else.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from src.brats.data import REGIONS
from src.brats.test_stats import test_stats

REGION_NAMES = {
    "TC": "Tümör çekirdeği (TC)",
    "WT": "Tüm tümör (WT)",
    "ET": "Kontrast tutan tümör (ET)",
}


class ModelCardError(ValueError):
    """The input files cannot support an honest model card."""


def _read_json(path: Path, what: str) -> dict:
    if not path.is_file():
        raise ModelCardError(f"{what} not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ModelCardError(f"{what} is not valid JSON: {path} ({exc})") from exc
    if not isinstance(data, dict):
        raise ModelCardError(f"{what} should be a JSON object: {path}")
    return data


def _number(value) -> float:
    """Accept only a real, finite number; anything else is a broken file."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ModelCardError(f"Expected a number, got {value!r}")
    return float(value)


def _fmt(value: float | None, digits: int) -> str:
    return "yok" if value is None else f"{value:.{digits}f}"


def _check_summary(summary: dict) -> None:
    """Refuse summaries that are not a finished held-out test evaluation."""
    if summary.get("subset") != "test":
        raise ModelCardError(
            f"The summary is for subset {summary.get('subset')!r}; a model card reports the held-out 'test' subset."
        )
    if not isinstance(summary.get("num_cases"), int) or summary["num_cases"] < 1:
        raise ModelCardError("The summary has no valid 'num_cases'.")
    try:
        for region in REGIONS:
            for key in ("mean", "median", "min"):
                _number(summary["dice"][region][key])
    except (KeyError, TypeError) as exc:
        raise ModelCardError(f"The summary is missing Dice values ({exc}).") from exc


def _check_history(history: dict) -> int:
    """Return the number of finished epochs."""
    losses = history.get("train_loss")
    if not isinstance(losses, list) or not losses:
        raise ModelCardError("history.json has no finished epochs ('train_loss' is empty or missing).")
    return len(losses)


def _split_lines(split: dict | None) -> list[str]:
    if split is None:
        return ["- Hasta ayrımı: `split.json` verilmedi; train / val sayıları bilinmiyor."]
    try:
        sizes = {k: len(split[k]) for k in ("train", "val", "test")}
    except (KeyError, TypeError) as exc:
        raise ModelCardError(f"split.json is missing a part ({exc}).") from exc
    total = sum(sizes.values())
    return [
        f"- Hasta ayrımı (`split.json`): {total} hasta = "
        f"{sizes['train']} eğitim (train) / {sizes['val']} doğrulama (val) / {sizes['test']} test.",
        "- Ayrım hasta bazındadır: bir hastanın hiçbir görüntüsü iki grupta birden yer almaz.",
    ]


def _check_stats(stats: dict, summary: dict) -> None:
    """The per-patient file must belong to this summary; mixing two evaluations would be misleading."""
    same = stats["n"] == summary["num_cases"] and all(
        math.isclose(stats["regions"][r]["mean"], summary["dice"][r]["mean"], abs_tol=1e-6) for r in REGIONS
    )
    if not same:
        raise ModelCardError("The per-patient CSV and the summary come from different evaluations.")


def _spread_lines(stats: dict | None) -> list[str]:
    """How sure the averages are, and how many patients went badly."""
    if stats is None:
        return ["", "Hasta bazındaki dosya (`test_per_case.csv`) verilmedi; güven aralığı ve kötü sonuçlu "
                "hasta sayısı yazılamıyor."]
    n = stats["n"]
    lines = [
        "",
        "#### Ortalamalar ne kadar kesin, kaç hastada kötü sonuç var?",
        "",
        "| Bölge | Ortalama Dice | %95 güven aralığı | Dice 0.5'in altında | Dice tam 0 |",
        "|---|---|---|---|---|",
    ]
    for region in REGIONS:
        r = stats["regions"][region]
        lines.append(
            f"| {REGION_NAMES[region]} | {_fmt(r['mean'], 3)} | {_fmt(r['ci95'][0], 3)} - {_fmt(r['ci95'][1], 3)} | "
            f"{r['below_half']} / {n} hasta | {r['zero']} / {n} hasta |"
        )
    lines += [
        "",
        f"Aralık bootstrap ile hesaplandı (`src/brats/test_stats.py`, tohum {stats['seed']}): {n} hastadan yerine "
        "koyarak tekrar tekrar örnek çekilir ve ortalamaların ortadaki %95'i alınır. "
        "**Bunlar grup sonucudur; tek bir hastadaki sonucun güveni değildir.**",
    ]
    return lines


def build_model_card(
    summary: dict, history: dict, split: dict | None = None, dataset: str | None = None,
    stats: dict | None = None, model_info: dict | None = None,
) -> str:
    """Return the model card as Markdown text. Raises ModelCardError on bad input.

    ``stats`` is the result of ``test_stats`` on the per-patient CSV;
    ``model_info`` is the content of ``model.json`` (digest of the weights, data set).
    """
    _check_summary(summary)
    if stats is not None:
        _check_stats(stats, summary)
    model_info = model_info or {}
    dataset = dataset or model_info.get("dataset")
    epochs_done = _check_history(history)

    lines = [
        "# Model kartı: NeuraScan 3D SegResNet",
        "",
        "> Bu dosya `python -m src.brats.model_card` ile, aşağıda adı geçen sonuç dosyalarından",
        "> otomatik üretildi. Elle sayı eklemeyin; sonuçlar değişirse komutu yeniden çalıştırın.",
        "",
        "> **Tıbbi cihaz değildir.** Bu model bir öğrenci araştırma projesidir. Teşhis ya da tedavi",
        "> kararı için kullanılamaz; her çıktı uzman bir radyolog tarafından kontrol edilmelidir.",
        "",
        "## Model",
        "",
        "- Mimari: 3D SegResNet (MONAI).",
        "- Girdi: 4 MR sekansı, bu sırayla: FLAIR, T1, T1ce, T2.",
        "- Çıktı: 3 iç içe bölge: TC (tümör çekirdeği), WT (tüm tümör), ET (kontrast tutan tümör).",
        *([f"- Ağırlık dosyasının özeti (sha256): `{model_info['sha256']}`. Aşağıdaki sonuçlar yalnızca bu dosya için geçerlidir."]
          if model_info.get("sha256") else []),
        "",
        "## Veri ve eğitim",
        "",
    ]
    if dataset:
        lines.append(f"- Veri seti: {dataset}")
    else:
        lines.append("- Veri seti: belirtilmedi (`--dataset` ile ekleyin). Hat BraTS klasör düzenini bekler.")
    if model_info.get("dataset_note"):
        lines.append(f"- Hasta sayısı hakkında: {model_info['dataset_note']}")
    if model_info.get("label_note"):
        lines.append(f"- Etiket tanımı: {model_info['label_note']}")
    lines += _split_lines(split)
    lines.append(f"- Tamamlanan epoch sayısı (`history.json`): {epochs_done}")
    epoch = summary.get("checkpoint_epoch")
    if isinstance(epoch, int):
        name = Path(str(summary.get("checkpoint", ""))).name
        # Only best_model.pt is, by construction, the epoch with the best val Dice.
        why = " (doğrulama Dice'ı en yüksek olan, `best_model.pt`)" if name == "best_model.pt" else ""
        lines.append(f"- Test edilen ağırlıklar: {epoch}. epoch sonundaki ağırlıklar{why}.")
    val = history.get("val_dice_mean")
    if isinstance(val, list) and val:
        lines.append(f"- En yüksek doğrulama (val) ortalama Dice: {_fmt(_number(max(val)), 4)}")

    tta = summary.get("tta")
    min_vox = summary.get("min_component_voxels")
    lines += [
        "",
        "## Test sonuçları",
        "",
        f"Model eğitim sırasında hiç görmediği **{summary['num_cases']} test hastasında** ölçüldü "
        "(`test_summary.json`).",
        "",
        *([model_info["test_note"], ""] if model_info.get("test_note") else []),
        "Değerlendirme ayarları: "
        f"test-time augmentation (TTA) {'açık' if tta is True else 'kapalı' if tta is False else 'kayıtlı değil'}, "
        "küçük parça temizleme "
        + (f"{min_vox} voksel" if isinstance(min_vox, int) and min_vox > 0
           else "kapalı" if min_vox == 0 else "kayıtlı değil")
        + (f", {summary['et_min_voxels']} vokselden küçük ET yok sayılır (sınır doğrulama hastalarında seçildi)"
           if summary.get("et_min_voxels") else "")
        + ".",
        "",
        "### Dice (0 ile 1 arası, yüksek iyi)",
        "",
        "| Bölge | Ortalama | Medyan | En kötü vaka |",
        "|---|---|---|---|",
    ]
    for region in REGIONS:
        d = summary["dice"][region]
        lines.append(
            f"| {REGION_NAMES[region]} | {_fmt(_number(d['mean']), 4)} | "
            f"{_fmt(_number(d['median']), 4)} | {_fmt(_number(d['min']), 4)} |"
        )

    lines += _spread_lines(stats)

    lines += ["", "### HD95 (milimetre, düşük iyi)", ""]
    hd95 = summary.get("hd95")
    if not isinstance(hd95, dict):
        lines.append(
            "Bu özet dosyasında HD95 yok (HD95 eklenmeden önceki bir `evaluate` sürümüyle üretilmiş). "
            "Görmek için değerlendirmeyi yeniden çalıştırın."
        )
    else:
        lines += [
            "| Bölge | Ortalama | Medyan | En iyi | En kötü | Tanımsız vaka |",
            "|---|---|---|---|---|---|",
        ]
        for region in REGIONS:
            h = hd95.get(region)
            if not isinstance(h, dict):
                raise ModelCardError(f"The summary's hd95 section has no entry for {region}.")
            cells = [None if h.get(k) is None else _number(h[k]) for k in ("mean", "median", "min", "max")]
            undefined = h.get("num_undefined")
            lines.append(
                f"| {REGION_NAMES[region]} | " + " | ".join(_fmt(c, 2) for c in cells)
                + f" | {undefined if isinstance(undefined, int) else 'bilinmiyor'} |"
            )
        lines += [
            "",
            "HD95, tahminin sınırı ile uzman maskesinin sınırı arasındaki uzaklığın %95'lik değeridir. "
            "Bölge hem tahminde hem gerçekte yoksa 0 sayılır. Bölge yalnızca birinde varsa "
            "(model kaçırdı ya da uydurdu) HD95 tanımsızdır: ortalamaya katılmaz, "
            "\"Tanımsız vaka\" sütununda sayılır. Bu vakaların Dice değeri 0'dır.",
        ]
        for region in REGIONS:
            h = hd95[region]
            if h.get("num_undefined") and h.get("mean") is not None:
                lines += [
                    "",
                    f"**Dikkat:** {REGION_NAMES[region]} için HD95 ortalaması ve medyanı {summary['num_cases']} hastanın "
                    f"{h['num_finite']} tanesinden hesaplandı. Dışarıda kalan {h['num_undefined']} vaka en kötü sonuçlardır "
                    "(bölge tümüyle kaçırıldı ya da uyduruldu); yani bu HD95 değerleri gerçekte olduğundan iyi görünür.",
                ]

    lines += [
        "",
        "## Kullanım amacı",
        "",
        "- Araştırma ve eğitim: beyin MR'ında glioma bölgelerini işaretleme ve hacim ölçme denemeleri.",
        "- Yalnızca uzman denetiminde, karar destek fikrini göstermek için yerel bir prototip.",
        "",
        "## Sınırlar",
        "",
        "1. **Tıbbi cihaz değildir.** Herhangi bir düzenleyici onayı yoktur; teşhis için kullanılamaz.",
        "2. **Yalnızca glioma görmüştür.** Menenjiyom, metastaz, inme, MS gibi durumları tanımaz; "
        "onlarda yanlış işaretleme yapabilir ya da hiçbir şey işaretlemeyebilir.",
        "3. **Yalnızca BraTS gibi hazırlanmış girdi.** Dört sekans birbirine hizalanmış, kafatası "
        "çıkarılmış ve 1 mm vokselli olmalıdır. Ham hastane DICOM serilerinde sonuç güvenilir değildir. "
        "(Eksen sırası önemli değildir: her dosya analizden önce eğitim düzeni olan LPS'ye çevrilir.)",
        "4. **Eksik sekansla çalışır, ama daha az bilgiyle.** Yukarıdaki sonuçlar dört sekansla ölçüldü; eksik sekansla "
        "sonuçlar `test_missing_table.json` dosyasındadır (ölçüldüyse) ve bunların yerine geçmez."
        if summary.get("supports_missing") else
        "4. **Dört sekansın dördü de gerekir.** Biri eksikse model çalışmaz.",
        "5. **Sağlıklı beyin görmemiştir.** \"Tümör var mı\" sorusu için eğitilmedi; \"tümör nerede\" sorusu için eğitildi.",
        ("6. **Bu karttaki test hastaları eğitimle aynı kaynaklardandır.** " if model_info.get("several_sources")
         else "6. **Tek veri setinde ölçüldü.** ")
        + "Başka hastanelerin cihazlarına ve hastalarına genellenmeyebilir; "
        "başka merkezin sonuçları bu kartta değil, `docs/MODEL_EGITIMI.md` 12. bölümdedir.",
        "",
        "## Kaynak dosyalar",
        "",
        "- `test_summary.json`: test sonuçları (`python -m src.brats.evaluate`)",
        "- `history.json`: eğitim geçmişi (`python -m src.brats.train`)",
    ]
    if split is not None:
        lines.append("- `split.json`: hasta ayrımı")
    if stats is not None:
        lines.append("- `test_per_case.csv`: hasta başına test sonuçları")
    if model_info:
        lines.append("- `model.json`: ağırlık dosyasının özeti ve veri seti bilgisi")
    return "\n".join(lines) + "\n"


def write_model_card(
    summary_path: str | Path,
    history_path: str | Path,
    out_path: str | Path,
    split_path: str | Path | None = None,
    dataset: str | None = None,
) -> Path:
    """Read the result files, build the card and write it. Refuses on missing or broken files.

    If ``split_path`` is not given, ``split.json`` next to ``history.json``
    is used when it exists (training writes both into the same folder).
    ``test_per_case.csv`` and ``model.json`` next to the summary are used when they exist.
    """
    summary = _read_json(Path(summary_path), "Test summary")
    history = _read_json(Path(history_path), "Training history")
    if split_path is None:
        guess = Path(history_path).parent / "split.json"
        split = _read_json(guess, "Split file") if guess.is_file() else None
    else:
        split = _read_json(Path(split_path), "Split file")

    folder = Path(summary_path).parent
    per_case, info_path = folder / "test_per_case.csv", folder / "model.json"
    try:
        stats = test_stats(per_case) if per_case.is_file() else None
    except ValueError as exc:
        raise ModelCardError(f"The per-patient CSV is broken: {exc}") from exc
    model_info = _read_json(info_path, "Model info") if info_path.is_file() else None

    text = build_model_card(summary, history, split, dataset, stats, model_info)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Write a Turkish model card from real result files.")
    parser.add_argument("--summary", required=True, help="test_summary.json written by src.brats.evaluate")
    parser.add_argument("--history", required=True, help="history.json written by src.brats.train")
    parser.add_argument("--split", default=None, help="split.json (default: next to history.json, if present)")
    parser.add_argument("--dataset", default=None, help='Dataset name to print, e.g. "BraTS2020 training set"')
    parser.add_argument("--out", default="docs/MODEL_KARTI.md")
    args = parser.parse_args()

    try:
        out = write_model_card(args.summary, args.history, args.out, args.split, args.dataset)
    except ModelCardError as exc:
        raise SystemExit(f"Model card NOT written: {exc}") from exc
    print(f"Model card written: {out}")


if __name__ == "__main__":
    main()
