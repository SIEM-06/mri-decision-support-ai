# NeuraScan AI: Brain MRI Decision Support (PoC)

[![CI](https://github.com/SIEM-06/mri-decision-support-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/SIEM-06/mri-decision-support-ai/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-U--Net-EE4C2C?logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A **local-only** proof of concept that runs a pre-trained **U-Net** on a brain MRI slice. It shows the predicted abnormal region as a **heatmap overlay**, calculates a confidence score and exports a **PDF report**. All processing happens on your machine: no patient data is sent to any external API.

> ⚠️ **Research / educational use only.** This is **not** a certified medical device and must not be used for diagnosis. Every result must be reviewed by a qualified radiologist.

---

## What it does

```
MRI slice (PNG/JPG) ─▶ preprocess ─▶ U-Net (local) ─▶ probability mask
                                                      │
              PDF report ◀── confidence + severity ◀──┴─▶ heatmap overlay
```

- **Local inference** with a pre-trained brain-segmentation U-Net ([`mateuszbuda/brain-segmentation-pytorch`](https://github.com/mateuszbuda/brain-segmentation-pytorch), trained on FLAIR MRI for lower-grade glioma segmentation)
- **Automatic device selection**: CUDA / ROCm → DirectML (AMD and Intel on Windows) → CPU, with a safe fallback
- **Preprocessing**: resizes to 256×256 and applies per-channel z-score normalisation (handles constant images safely)
- **Heatmap overlay**: sigmoid probability mask blended with a JET colormap
- **Decision-support metrics**: anomaly confidence (mean probability inside the predicted region) and an indicative severity level (LOW / MODERATE / HIGH)
- **PDF report** (fpdf2) showing the original slice next to the heatmap, case ID, notes and a medical disclaimer
- **Streamlit dashboard** to upload an image, inspect the results and download a PNG or PDF

## Training our own 3D model (new)

`src/brats/` adds a full pipeline for training a **3D SegResNet (MONAI)** on **BraTS**: all four MRI sequences in, three tumour regions (TC / WT / ET) out, with a fixed patient-level train / val / test split and a Dice report on held-out patients.

```bash
python -m src.brats.train    --data-dir <BraTS folder> --out-dir runs/segresnet
python -m src.brats.evaluate --data-dir <BraTS folder> --checkpoint runs/segresnet/best_model.pt \
                             --split runs/segresnet/split.json --out-dir runs/segresnet/eval
python -m src.brats.predict  --checkpoint runs/segresnet/best_model.pt \
                             --flair f.nii --t1 t1.nii --t1ce t1ce.nii --t2 t2.nii --out pred.nii.gz
```

No trained weights are included yet. The Streamlit app still uses the 2D pre-trained U-Net until a model has been trained and evaluated. Full walkthrough (Turkish): [`docs/MODEL_EGITIMI.md`](docs/MODEL_EGITIMI.md).

## Project structure

```
├── src/
│   ├── inference.py         # device selection + U-Net wrapper (BrainSegmenter)
│   ├── image_utils.py       # loading, preprocessing, heatmap overlay
│   ├── report_generator.py  # confidence score, severity, PDF report
│   └── brats/               # 3D SegResNet training, evaluation, prediction (BraTS)
├── ui/app.py                # Streamlit dashboard
├── test_poc.py              # end-to-end pipeline script (sample → heatmap)
├── tests/                   # unit tests (pytest)
└── PHASE1_PLAN.md           # development roadmap
```

## Getting started

```bash
git clone https://github.com/SIEM-06/mri-decision-support-ai.git
cd mri-decision-support-ai
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Run the dashboard:**

```bash
streamlit run ui/app.py
```

**Run the end-to-end pipeline** (writes `data/output_heatmap.png`):

```bash
python test_poc.py
```

The model weights are downloaded from `torch.hub` the first time you run it and are cached after that. If no sample MRI image can be downloaded, the script generates a synthetic MRI-like slice so the pipeline still runs.

**Run the tests:**

```bash
pip install pytest
pytest
```

## Roadmap

- [x] Phase 1: slice → pre-trained U-Net → heatmap (local pipeline)
- [x] Phase 2: Streamlit UI + PDF report export
- [x] 3D SegResNet training + held-out evaluation pipeline on BraTS (NIfTI volumes, Dice)
- [ ] Train on full BraTS2020 and publish held-out Dice
- [ ] Wire the trained 3D model into the UI (volume upload, slice browsing, volumes in cm3)
- [ ] DICOM import + preprocessing (registration, skull stripping) for non-BraTS scans
- [ ] LLM-assisted plain-language report explanation

## Tech stack

Python · PyTorch · MONAI · nibabel · OpenCV · NumPy · Streamlit · fpdf2 · pytest · GitHub Actions

---

## 🇹🇷 Türkçe özet

Beyin MR kesitlerini **tamamen yerelde** analiz eden bir karar destek prototipi. Önceden eğitilmiş bir U-Net modeli şüpheli bölgeyi tahmin eder. Sonuç ısı haritası (heatmap) olarak görüntünün üzerine bindirilir, bir güven skoru hesaplanır ve PDF rapor oluşturulur. Hasta verisi hiçbir dış servise gönderilmez. Streamlit arayüzüyle görüntü yüklenip sonuçlar incelenebilir.

> Tıbbi cihaz değildir, teşhis amacıyla kullanılamaz. Yalnızca araştırma ve eğitim amaçlıdır.

## License

Code: [MIT](LICENSE) © 2026 Arda Furkan Deveci. The pre-trained model weights belong to their original authors and are covered by their own license.
