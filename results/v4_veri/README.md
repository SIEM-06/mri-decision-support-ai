# v4 verisi: denetim

- `brats2023_gli.csv`: BraTS 2023 GLI eğitim setindeki 1.251 çekimin kaynağı ve etiket başına voksel sayısı. Kaynak: TCIA `BraTS2021_MappingToTCIA.xlsx` (https://www.cancerimagingarchive.net/analysis-result/rsna-asnr-miccai-brats-2021/); sayılar bizim ölçümümüz.
- `brats2023_audit.json`: `python -m src.brats.label_audit` çıktısı.

Ne anlama geldiği: `docs/superpowers/specs/2026-12-27-v4-model-tasarim.md`, Ek 1. Hasta görüntüsü yoktur.

UTSW-Glioma (TCIA, https://doi.org/10.7937/DFAE-1B86, CC BY 4.0), yalnızca elle düzeltilmiş 362 maske, Ek 2:
- `utsw.csv`: bizim düzelttiğimiz maskelerde etiket başına voksel, evre ve maskeye ne yapıldığı (`python -m src.brats.utsw_masks`).
- `utsw_audit.json`: aynı etiket denetimi. `utsw_hastalar.json`: ayrımın girdisi; `testable: false` olan (onarılmış) maskeler test edilmez.
- `eski_test_hastalari.json`: 55 test hastamızın BraTS 2023'teki karşılığı (`src/brats/same_scan.py`).
- `split.json`, `repeat.json`, `split_report.json`: `python -m src.brats.split_v4 --out results/v4_veri/split.json` çıktısı; eğitim bunları okur.
