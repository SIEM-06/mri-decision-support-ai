# NeuraScan AI: Brain MRI Decision Support

[![CI](https://github.com/SIEM-06/mri-decision-support-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/SIEM-06/mri-decision-support-ai/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-3D%20SegResNet-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A **local-only** decision-support prototype for brain MRI. A 3D SegResNet segments glioma sub-regions from four MRI sequences; a browser-based workstation turns the mask into volumes, diameters and a plain-language summary for the radiologist. No patient data leaves the machine.

> ⚠️ **Research / educational use only.** This is **not** a certified medical device and must not be used for diagnosis. Every result must be reviewed by a qualified radiologist.

---

## Why this project

My older sister has brain cancer. Watching what she goes through is why I started building this: I want to help make tools that let radiologists measure and follow brain tumours faster and more consistently.

This software does not diagnose or treat anyone, including her. It is a student research project, built in the open so others can learn from it, check it, and improve it.

## Radiologist workstation

![Workstation showing a fake sample case segmented by the demo model](docs/img/arayuz.png)

*Sample case made of synthetic data, segmented by the demo model. Not a real patient.*

```bash
pip install -r requirements.txt
python -m backend.make_demo   # optional: demo model + sample case from fake data
python -m backend             # opens http://127.0.0.1:8000
```

- Upload FLAIR, T1, T1ce and T2 (NIfTI, BraTS-style preprocessing) with an optional patient label and study date; analysis runs locally, one case at a time
- Three-plane viewer ([NiiVue](https://github.com/niivue/niivue)) in radiological convention, with per-region overlays, opacity and sequence switching
- Volumes (cm³), largest axial diameters (mm), approximate side and midline crossing, jump to the largest slice
- Summary sentence built from the measurements by a fixed template (no LLM, no "confidence %" or "severity" scores)
- **Input quality warnings** at upload: voxel size far from 1 mm, non-BraTS grid size or orientation, sequences whose affines differ (likely misaligned), empty or near-constant sequences. Shown on screen and in the PDF; unreadable files or mismatched shapes are rejected outright
- **Follow-up comparison** with another finished case (same patient listed first): volume change in cm³ and %, diameter change, days between studies. Measurements only: the scans are not registered and no response category (RANO etc.) is derived
- Radiologist review (agree / partly / wrong + note) stored with the case; Turkish PDF report (optionally with the comparison)
- Case management: list, edit patient label / study date, delete (refused while an analysis runs)
- Keyboard shortcuts (`?` for the list)
- **Model honesty**: the model in use, its held-out test Dice and mean HD95 (mm) are shown only if a `test_summary.json` sits next to the weights; otherwise the UI and PDF say the model has not been tested. A demo model trained on synthetic data is flagged in red everywhere

FastAPI backend, plain HTML/CSS/JS frontend with no build step. Guide (Turkish): [`docs/ARAYUZ.md`](docs/ARAYUZ.md).

## Training the model

`src/brats/` is a full pipeline for training a **3D SegResNet (MONAI)** on **BraTS**: all four MRI sequences in, three nested tumour regions (TC / WT / ET) out, with a fixed patient-level train / val / test split (no patient in two groups) and a report on held-out patients.

```bash
python -m src.brats.train      --data-dir <BraTS folder> --out-dir runs/segresnet [--resume --max-hours 8]
python -m src.brats.evaluate   --data-dir <BraTS folder> --checkpoint runs/segresnet/best_model.pt \
                               --split runs/segresnet/split.json --out-dir runs/segresnet/eval
python -m src.brats.predict    --checkpoint runs/segresnet/best_model.pt \
                               --flair f.nii --t1 t1.nii --t1ce t1ce.nii --t2 t2.nii --out pred.nii.gz
python -m src.brats.model_card --summary runs/segresnet/eval/test_summary.json \
                               --history runs/segresnet/history.json --out docs/MODEL_KARTI.md
```

- **Metrics:** Dice and HD95 (95th-percentile Hausdorff distance, mm) per region, with explicit rules for empty masks (undefined HD95 is counted, not averaged in).
- **Optional flags** for `evaluate` and `predict`, both **off by default** and recorded in the summary when used: `--tta` (average over mirrored copies, 4x slower) and `--min-component-voxels N` (remove blobs smaller than N voxels). The workstation runs with both off.
- **Model card:** `src.brats.model_card` writes a Turkish one-page card (data, split, test Dice/HD95, intended use, limits) using only numbers from the result files; it refuses to write one from missing or non-test results.
- **Kaggle:** [`notebooks/kaggle_egitim.ipynb`](notebooks/kaggle_egitim.ipynb) runs the whole thing on a free Kaggle GPU and zips the deliverables.

**First trained model (December 2026).** A SegResNet trained for 100 epochs on BraTS2020 (Kaggle, 2x T4) reached, on 55 held-out test patients, mean Dice TC 0.8253 / WT 0.9098 / ET 0.7191 and mean HD95 8.46 / 7.61 / 9.07 mm (no TTA, no post-processing). These are research measurements on one public glioma dataset, not clinical validation. Full numbers and limits: [`docs/MODEL_KARTI.md`](docs/MODEL_KARTI.md); raw result files: [`results/segresnet_brats2020/`](results/segresnet_brats2020/). The weights (`best_model.pt`, 18 MB) are not stored in git. Put `best_model.pt` and its `test_summary.json` in `models/` and the workstation uses it; `python -m backend.make_demo` creates a demo model from synthetic data so the screens can be tried. Walkthroughs (Turkish): [`docs/MODEL_EGITIMI.md`](docs/MODEL_EGITIMI.md), [`docs/KAGGLE_REHBERI.md`](docs/KAGGLE_REHBERI.md).

## Documentation

All guides are in Turkish.

| Guide | What it covers |
|---|---|
| [`docs/KOD_REHBERI.md`](docs/KOD_REHBERI.md) | **Code guide:** a guided tour of the whole codebase for beginners, from four NIfTI files to the PDF, file by file, with core concepts (Dice, sliding window, HD95, TTA, affine, data leakage), a self-test and first changes to try |
| [`docs/ARAYUZ.md`](docs/ARAYUZ.md) | Using the workstation: running, connecting your model, warnings, follow-up comparison, API, known limits |
| [`docs/MODEL_EGITIMI.md`](docs/MODEL_EGITIMI.md) | Training the 3D model: BraTS, split, preprocessing, SegResNet, training loop, evaluation, TTA and post-processing, model card |
| [`docs/KAGGLE_REHBERI.md`](docs/KAGGLE_REHBERI.md) | Step-by-step first training run on Kaggle |
| [`docs/superpowers/specs/`](docs/superpowers/specs/2026-12-03-radyolog-arayuzu-design.md), [`docs/superpowers/plans/`](docs/superpowers/plans/2026-12-03-radyolog-arayuzu.md) | Original design and implementation plan of the workstation |

[`docs/MODEL_KARTI.md`](docs/MODEL_KARTI.md) is the model card of the first trained model, generated by `src.brats.model_card` from the files in [`results/segresnet_brats2020/`](results/segresnet_brats2020/) (test summary, per-patient scores, training history, patient split).

## Project structure

```
├── backend/                 # FastAPI server: cases, analysis job, quality checks, comparison, review, PDF
├── frontend/                # workstation UI (plain HTML/CSS/JS + vendored NiiVue)
├── src/brats/               # 3D SegResNet: data, training, evaluation (Dice/HD95), prediction,
│                            #   post-processing, measurements, model card, synthetic test data
├── notebooks/               # ready-to-run Kaggle training notebook
├── docs/                    # guides (Turkish)
├── tests/                   # pytest suite
└── src/{inference,image_utils,report_generator}.py, test_poc.py   # legacy 2D PoC (unused by the app)
```

The legacy files are from the first phase (`PHASE1_PLAN.md`): one 2D slice through a pre-trained torch.hub U-Net to a heatmap. The workstation does not use them; their tests still run and they are kept for history.

## Tests

```bash
pip install pytest httpx
pytest -q
```

The suite runs on CPU in well under a minute: it builds a tiny synthetic BraTS-shaped dataset and a barely trained checkpoint, then exercises training, evaluation, prediction, the API and the PDF. CI runs it on every push to `main` and every pull request.

## Roadmap

- [x] Phase 1: slice → pre-trained U-Net → heatmap (legacy 2D PoC)
- [x] Phase 2: Streamlit UI + PDF report export (replaced by the workstation)
- [x] 3D SegResNet training + held-out evaluation pipeline on BraTS (NIfTI volumes, Dice)
- [x] HD95, optional test-time augmentation and small-blob removal, model card generator
- [x] Train on full BraTS2020 and publish held-out Dice / HD95 with a model card
- [ ] External validation on data from another source
- [x] Radiologist workstation: volume upload, three-plane viewer, measurements, review, PDF
- [x] Follow-up comparison between two studies (measurements only, scans not registered)
- [x] Input quality warnings, case metadata (patient label, study date), case deletion
- [ ] Lobe-level location (atlas)
- [ ] DICOM import + preprocessing (registration, skull stripping) for non-BraTS scans
- [ ] LLM-assisted plain-language report explanation

## Tech stack

Python · PyTorch · MONAI · nibabel · FastAPI · NiiVue · fpdf2 · pytest · GitHub Actions

---

## 🇹🇷 Türkçe özet

Beyin MR görüntülerini **tamamen yerelde** analiz eden bir karar destek prototipi. Kendi eğittiğimiz 3D SegResNet, dört sekanstan glioma bölgelerini çizer; tarayıcıda açılan çalışma ekranı bunu hacim, çap ve düz cümleyle özetleyip radyoloğa sunar. Hasta verisi hiçbir dış servise gönderilmez.

**Neden bu proje:** Ablam beyin kanseri. Onun yaşadıklarını görmek bu projeye başlamamın sebebi: radyologların beyin tümörlerini daha hızlı ve tutarlı ölçüp takip etmesine yardımcı olacak araçlar geliştirmek istiyorum. Bu yazılım kimseye tanı koymaz, kimseyi tedavi etmez; herkesin öğrenebilmesi, denetleyebilmesi ve geliştirebilmesi için açık yürütülen bir öğrenci araştırma projesidir.

**Neler var:** dört sekans yükleme ve yerelde analiz; üç düzlemli görüntüleyici; hacim, çap, taraf ve orta hat ölçümleri; şablonla kurulan bulgu cümlesi; yüklemede girdi uyarıları (voksel boyutu, yönelim, hizasız ya da boş sekans); aynı hastanın önceki çekimiyle ölçüm karşılaştırması (hizalama yok, yanıt kategorisi yok); radyolog değerlendirmesi ve Türkçe PDF rapor. Eğitim tarafında hasta bazlı train/val/test ayrımı, Dice ve HD95 ölçümü, varsayılan olarak kapalı TTA ve küçük parça temizleme seçenekleri ve gerçek sonuç dosyalarından model kartı üreten bir komut var.

**İlk eğitilmiş model (Aralık 2026):** BraTS2020 üzerinde 100 epoch eğitilen SegResNet, eğitimde hiç görmediği 55 test hastasında ortalama Dice TC 0.8253 / WT 0.9098 / ET 0.7191, ortalama HD95 8.46 / 7.61 / 9.07 mm aldı (TTA ve son işlem kapalı). Bu sayılar tek bir açık glioma veri setinde yapılmış araştırma ölçümüdür, klinik doğrulama değildir. Ayrıntı ve sınırlar: [model kartı](docs/MODEL_KARTI.md). Model ağırlığı (`best_model.pt`) git'te tutulmaz. Arayüz, modelin test sonucu yanında yoksa "test edilmedi" der; sahte veriyle eğitilen demo model her yerde kırmızı uyarıyla işaretlenir. `src/inference.py`, `src/image_utils.py`, `src/report_generator.py` ve `test_poc.py` ilk aşamadan kalan 2D deneme dosyalarıdır; uygulama bunları kullanmaz.

Rehberler: [kod rehberi (kodun tamamı, yeni başlayanlar için)](docs/KOD_REHBERI.md) · [arayüz](docs/ARAYUZ.md) · [model eğitimi](docs/MODEL_EGITIMI.md) · [Kaggle adım adım](docs/KAGGLE_REHBERI.md)

> Tıbbi cihaz değildir, teşhis amacıyla kullanılamaz. Yalnızca araştırma ve eğitim amaçlıdır.

## License

Code: [MIT](LICENSE) © 2026 Arda Furkan Deveci. The pre-trained 2D U-Net used by the legacy PoC (downloaded via torch.hub) belongs to its original authors and is covered by its own license.
