# Radyolog çalışma ekranı: uygulama planı

**Goal:** 3D model çıktısını ölçüm ve özetle gösteren yerel web arayüzü.
**Architecture:** FastAPI sunucu `src/brats` ile analiz eder ve derlemesiz statik arayüzü sunar; NiiVue tarayıcıda NIfTI gösterir.
**Tech Stack:** Python, FastAPI, MONAI, nibabel, fpdf2, NiiVue 0.69 (yerel kopya), düz JS.
**Spec:** `docs/superpowers/specs/2026-12-03-radyolog-arayuzu-design.md`

## Global Constraints
- Dış ağa istek yok; tüm varlıklar repoda.
- Arayüz metinleri Türkçe.
- Ölçülmemiş skor gösterilmez.

## Review Focus
- Tümörsüz tahmin: ölçümler 0, özet "bölge işaretlenmedi", arayüz çökmez.
- Sekansların boyutu birbirini tutmuyor: yükleme 400 ve anlaşılır mesaj.
- NIfTI olmayan dosya: 400.
- Model dosyası yok: sunucu açılır, arayüz ne yapılacağını söyler, yükleme reddedilir.
- Analiz sırasında hata: vaka `failed`, mesaj arayüzde görünür.

## Tasks
1. `src/brats/analysis.py` — `analyze_segmentation(labels, affine, brain_mask) -> dict` (`volumes_cm3`, `diameters_mm`, `side`, `crosses_midline`, `key_voxel`, `key_mm`, `has_tumor`) ve `summary_sentence(analysis) -> str`. Test: `tests/test_brats_analysis.py`.
2. `backend/model_info.py`, `backend/cases.py`, `backend/report.py`, `backend/app.py`, `backend/__main__.py`, `backend/make_demo.py`. Test: `tests/test_backend.py` (TestClient; Review Focus maddeleri burada).
3. `frontend/` — görüntüleyici ve panel. Doğrulama: Playwright ile gerçek tarayıcıda yükle → analiz → katman kapat → piksel değişimi; ekran görüntüsü.
4. Eski `ui/app.py` ve Streamlit bağımlılığını kaldır; README, CI, requirements.
