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

- Upload FLAIR, T1, T1ce and T2 (NIfTI, BraTS-style preprocessing); analysis runs locally
- Three-plane viewer ([NiiVue](https://github.com/niivue/niivue)) with per-region overlays, opacity and sequence switching
- Volumes (cm³), largest axial diameters (mm), side, midline crossing, jump to the largest slice
- Summary sentence built from the measurements by a fixed template (no LLM)
- Radiologist review (agree / partly / wrong + note) stored with the case; PDF report
- Follow-up: compare volumes and diameters with an earlier study of the same patient (no registration, no response category)
- Input checks at upload (voxel size, orientation, misaligned or empty sequences) shown as warnings
- Keyboard shortcuts (`?` for the list)
- The model's held-out test Dice and its limits are shown on every case

FastAPI backend, plain HTML/CSS/JS frontend with no build step. Guide (Turkish): [`docs/ARAYUZ.md`](docs/ARAYUZ.md).

## Training the model

`src/brats/` adds a full pipeline for training a **3D SegResNet (MONAI)** on **BraTS**: all four MRI sequences in, three tumour regions (TC / WT / ET) out, with a fixed patient-level train / val / test split and a Dice report on held-out patients.

```bash
python -m src.brats.train    --data-dir <BraTS folder> --out-dir runs/segresnet
python -m src.brats.evaluate --data-dir <BraTS folder> --checkpoint runs/segresnet/best_model.pt \
                             --split runs/segresnet/split.json --out-dir runs/segresnet/eval
python -m src.brats.predict  --checkpoint runs/segresnet/best_model.pt \
                             --flair f.nii --t1 t1.nii --t1ce t1ce.nii --t2 t2.nii --out pred.nii.gz
```

No trained weights are included. Put your `best_model.pt` in `models/` and the workstation uses it. Walkthroughs (Turkish): [`docs/MODEL_EGITIMI.md`](docs/MODEL_EGITIMI.md), [`docs/KAGGLE_REHBERI.md`](docs/KAGGLE_REHBERI.md).

## Project structure

```
├── backend/                 # FastAPI server: cases, analysis job, review, PDF report
├── frontend/                # workstation UI (plain HTML/CSS/JS + vendored NiiVue)
├── src/brats/               # 3D SegResNet: data, training, evaluation, prediction, measurements
├── notebooks/               # ready-to-run Kaggle training notebook
├── docs/                    # guides (Turkish)
├── tests/                   # pytest suite
└── src/{inference,image_utils,report_generator}.py, test_poc.py   # legacy 2D PoC (unused by the app)
```

## Tests

```bash
pip install pytest httpx
pytest
```

## Roadmap

- [x] Phase 1: slice → pre-trained U-Net → heatmap (local pipeline)
- [x] Phase 2: Streamlit UI + PDF report export (replaced)
- [x] 3D SegResNet training + held-out evaluation pipeline on BraTS (NIfTI volumes, Dice)
- [ ] Train on full BraTS2020 and publish held-out Dice
- [x] Radiologist workstation: volume upload, three-plane viewer, measurements, review, PDF
- [x] Follow-up comparison between two studies (measurements only, scans not registered)
- [ ] Lobe-level location (atlas)
- [ ] DICOM import + preprocessing (registration, skull stripping) for non-BraTS scans
- [ ] LLM-assisted plain-language report explanation

## Tech stack

Python · PyTorch · MONAI · nibabel · FastAPI · NiiVue · fpdf2 · pytest · GitHub Actions

---

## 🇹🇷 Türkçe özet

Beyin MR görüntülerini **tamamen yerelde** analiz eden bir karar destek prototipi. Kendi eğittiğimiz 3D SegResNet, dört sekanstan glioma bölgelerini çizer; tarayıcıda açılan çalışma ekranı bunu hacim, çap ve düz cümleyle özetleyip radyoloğa sunar. Hasta verisi hiçbir dış servise gönderilmez.

**Neden bu proje:** Ablam beyin kanseri. Onun yaşadıklarını görmek bu projeye başlamamın sebebi: radyologların beyin tümörlerini daha hızlı ve tutarlı ölçüp takip etmesine yardımcı olacak araçlar geliştirmek istiyorum. Bu yazılım kimseye tanı koymaz, kimseyi tedavi etmez; herkesin öğrenebilmesi, denetleyebilmesi ve geliştirebilmesi için açık yürütülen bir öğrenci araştırma projesidir.

Rehberler: [arayüz](docs/ARAYUZ.md) · [model eğitimi](docs/MODEL_EGITIMI.md) · [Kaggle adım adım](docs/KAGGLE_REHBERI.md)

> Tıbbi cihaz değildir, teşhis amacıyla kullanılamaz. Yalnızca araştırma ve eğitim amaçlıdır.

## License

Code: [MIT](LICENSE) © 2026 Arda Furkan Deveci. The pre-trained model weights belong to their original authors and are covered by their own license.
