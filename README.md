# NeuraScan AI: Brain MRI Decision Support

[![CI](https://github.com/SIEM-06/mri-decision-support-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/SIEM-06/mri-decision-support-ai/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-3D%20SegResNet-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A **local-only** decision-support prototype for brain MRI. A 3D SegResNet segments glioma sub-regions from four MRI sequences; a browser-based workstation turns the mask into volumes, diameters and a fixed-template summary that the radiologist checks and can correct. No patient data leaves the machine.

> ⚠️ **Research / educational use only.** This is **not** a certified medical device and must not be used for diagnosis. Every result must be reviewed by a qualified radiologist.

---

## Why this project

My older sister has brain cancer. Watching what she goes through is why I started building this: I want to help make tools that let radiologists measure and follow brain tumours faster and more consistently.

This software does not diagnose or treat anyone, including her. It is a student research project, built in the open so others can learn from it, check it, and improve it.

## Radiologist workstation

![Start screen: sample patient on the left, upload form on the right](docs/img/baslangic.png)

| Case screen | 3D overview |
|---|---|
| ![Case screen with outlines in three planes and measurements beside them](docs/img/vaka.png) | ![Translucent brain surface with the segmented tumour inside](docs/img/3b.png) |

*The case shown is the bundled sample: a real public scan and a second, computer-made study derived from it (the two lower pictures). Image data: Medical Segmentation Decathlon, Task01, `BRATS_306`, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The sample may be in the model's training data, so it shows how the tool works, not how accurate it is.*

### Start it

| System | How |
|---|---|
| **Windows** | Download the repository and double-click `NeuraScan-Baslat.bat` |
| **Linux / macOS** | `./baslat.sh` |
| **By hand** | `pip install -r requirements.txt`, then `python -m backend` |

Python 3.11 or newer is needed. The two start scripts create a virtual environment and install the packages on the first run (internet needed, a few minutes). After that the program works offline and opens http://127.0.0.1:8000.

**Try it without a model:** press "Örnek hastayı aç" on the start screen. Two finished studies open; no model file and no upload are needed. To analyse your own scans, put `best_model.pt` in `models/` (the weights are not in git).

### What it does

- **Input:** FLAIR, T1, T1ce and T2 as NIfTI, prepared like BraTS (aligned, skull-stripped). Unreadable, misaligned or non-finite input is refused; unusual voxel size, grid size or near-empty sequences give a warning. Any axis order is accepted and turned to LPS before the model runs
- **Viewer** ([NiiVue](https://github.com/niivue/niivue)): three planes in radiological convention, mask as outline or fill, slice rail showing where the tumour is, contrast tools, ruler, 3D overview
- **Measurements:** volumes (cm³), separate foci, largest axial diameters of the whole tumour and of the enhancing part (mm), approximate side and midline crossing. The summary sentence comes from a fixed template (no LLM)
- **Correction:** the radiologist can redraw the mask with a brush; everything is measured again, and the model's own mask is kept
- **Model instability:** on request, the scan is segmented in four mirrored views and the places where the drawings differ are shown. This is not a confidence value
- **Follow-up:** two studies compared, or opened side by side, and a timeline per patient. Measurements only: scans are not registered to each other and no response category (RANO etc.) is derived
- **Review, PDF and JSON:** verdict (Uygun / Kısmen / Hatalı) and note, Turkish PDF report, JSON export
- **Traceability:** each analysis stores the SHA-256 of the weights and of the input files, the code version, library versions and settings. Test scores are shown only for the weights they were measured on
- **Local only:** the server listens on 127.0.0.1, refuses requests from other web sites and makes no outbound request

FastAPI backend; plain HTML/CSS/JS frontend with no build step. Guide (Turkish): [`docs/ARAYUZ.md`](docs/ARAYUZ.md). Three-minute demo script: [`docs/DEMO.md`](docs/DEMO.md).

## The model and its results

A 3D SegResNet (MONAI) trained for 100 epochs on BraTS2020 (369 patients: 259 train / 55 validation / 55 test, split by patient). Results on the 55 held-out test patients, without test-time augmentation or post-processing:

| Region | Mean Dice | 95 % CI | Median | Dice < 0.5 | Dice = 0 | Median HD95 |
|---|---|---|---|---|---|---|
| Whole tumour (WT) | 0.910 | 0.895 to 0.924 | 0.923 | 0 / 55 | 0 / 55 | 3.61 mm |
| Tumour core (TC) | 0.825 | 0.766 to 0.878 | 0.915 | 6 / 55 | 0 / 55 | 3.32 mm |
| Enhancing tumour (ET) | 0.719 | 0.641 to 0.790 | 0.848 | 9 / 55 | 5 / 55 | 3.00 mm (52 patients) |

The intervals are bootstrap intervals of the group mean, not a confidence for one patient. For ET, HD95 is undefined in 3 patients (region missed or invented) and leaves them out. These are research measurements on one public glioma dataset, not clinical validation. Details: [`docs/MODEL_KARTI.md`](docs/MODEL_KARTI.md); raw files: [`results/segresnet_brats2020/`](results/segresnet_brats2020/).

### Training your own

```bash
python -m src.brats.train      --data-dir <BraTS folder> --out-dir runs/segresnet [--resume --max-hours 8]
python -m src.brats.evaluate   --data-dir <BraTS folder> --checkpoint runs/segresnet/best_model.pt \
                               --split runs/segresnet/split.json --out-dir runs/segresnet/eval
python -m src.brats.predict    --checkpoint runs/segresnet/best_model.pt \
                               --flair f.nii --t1 t1.nii --t1ce t1ce.nii --t2 t2.nii --out pred.nii.gz
python -m src.brats.model_card --summary runs/segresnet/eval/test_summary.json \
                               --history runs/segresnet/history.json --out runs/segresnet/MODEL_KARTI.md
```

- `evaluate` reports Dice, HD95 and volume error (cm³) per region. Volume error was added after the published run, so **it has no published result yet**; [`notebooks/kaggle_degerlendirme.ipynb`](notebooks/kaggle_degerlendirme.ipynb) is there to measure it, and to compare with and without `--tta` on the validation patients.
- `--tta` (average over mirrored copies, 4x slower) and `--min-component-voxels N` (remove small blobs) are off by default; the workstation runs with both off.
- [`notebooks/kaggle_egitim.ipynb`](notebooks/kaggle_egitim.ipynb) runs the training on a free Kaggle GPU.

## Known limits

- Not a medical device. No clinical or external validation: one public dataset, one split.
- Trained on glioma patients only. It has never seen a healthy brain or another disease.
- No DICOM, no registration, no skull stripping: input must already be in BraTS form.
- The enhancing tumour is the weakest region: in 5 of 55 test patients Dice was 0.
- The error of the volume measurement (cm³) has not been measured yet.
- Side and midline are geometric approximations; no lobe names.
- Follow-up compares numbers only; it cannot say where the tumour changed.
- One user on one computer: no login, and stored cases are not encrypted.

## Documentation

All guides are in Turkish.

| Guide | What it covers |
|---|---|
| [`docs/KOD_REHBERI.md`](docs/KOD_REHBERI.md) | **Code guide:** a tour of the codebase for beginners, file by file, with core concepts, a self-test and first changes to try |
| [`docs/ARAYUZ.md`](docs/ARAYUZ.md) | Using the workstation: running, models, warnings, correction, follow-up, API, known limits |
| [`docs/DEMO.md`](docs/DEMO.md) | Three-minute jury demo with the sample patient, likely questions and answers |
| [`docs/MODEL_KARTI.md`](docs/MODEL_KARTI.md) | Model card, generated by `src.brats.model_card` from the result files |
| [`docs/MODEL_EGITIMI.md`](docs/MODEL_EGITIMI.md) | Training: BraTS, split, preprocessing, SegResNet, evaluation |
| [`docs/KAGGLE_REHBERI.md`](docs/KAGGLE_REHBERI.md) | Step by step on Kaggle: training and re-evaluating |
| [`docs/superpowers/`](docs/superpowers/) | Design documents of the workstation |

## Project structure

```
├── NeuraScan-Baslat.bat, baslat.sh   # start on Windows / Linux and macOS
├── backend/                 # FastAPI server: cases, analysis job, input checks, correction, comparison, PDF
│   └── assets/sample/       #   sample patient (CC BY-SA 4.0, not MIT)
├── frontend/                # workstation UI (plain HTML/CSS/JS + vendored NiiVue)
├── src/brats/               # 3D SegResNet: data, training, evaluation, prediction, orientation,
│                            #   measurements, stability, test statistics, model card
├── results/                 # result files of the published model (scores, split, history; no weights)
├── notebooks/               # Kaggle notebooks: training and re-evaluation
├── docs/                    # guides (Turkish)
└── tests/                   # pytest suite, and tests/js for the frontend helpers
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
node --test tests/js/*.mjs      # frontend helpers, needs Node
```

At version 2.0.0 this is 282 Python tests and 33 JavaScript tests. One Python test is skipped when the weights are not in `models/`. The suite runs on a CPU in about a minute with a tiny synthetic dataset and a barely trained checkpoint; one test runs a whole workflow and fails if anything tries to reach another computer. CI runs it on Linux (Python 3.11 and 3.13) and Windows (3.13) on every push to `main` and every pull request.

## Roadmap

- [x] 3D SegResNet training and held-out evaluation on BraTS2020, with a model card
- [x] Radiologist workstation: viewer, measurements, review, PDF
- [x] Mask correction, separate foci, follow-up timeline, model instability map, provenance
- [ ] Volume-error evaluation (cm³) on the test patients (code and notebook ready, not run yet)
- [ ] External validation on data from another source
- [ ] DICOM import, registration and skull stripping for scans that are not in BraTS form
- [ ] Registration of follow-up scans to each other
- [ ] Usability study with clinicians
- [ ] Lobe-level location (atlas)

## Tech stack

Python · PyTorch · MONAI · nibabel · FastAPI · NiiVue · fpdf2 · pytest · GitHub Actions

---

## 🇹🇷 Türkçe özet

Beyin MR görüntülerini **tamamen yerelde** analiz eden bir karar destek prototipi. Kendi eğittiğimiz 3D SegResNet, dört sekanstan glioma bölgelerini çizer; tarayıcıda açılan çalışma ekranı bunu hacme, çapa ve sabit şablonlu bir cümleye çevirir. Radyolog çizimi kontrol eder, gerekirse düzeltir. Hasta verisi hiçbir dış servise gönderilmez.

**Neden bu proje:** Ablam beyin kanseri. Onun yaşadıklarını görmek bu projeye başlamamın sebebi: radyologların beyin tümörlerini daha hızlı ve tutarlı ölçüp takip etmesine yardımcı olacak araçlar geliştirmek istiyorum. Bu yazılım kimseye tanı koymaz, kimseyi tedavi etmez; herkesin öğrenebilmesi, denetleyebilmesi ve geliştirebilmesi için açık yürütülen bir öğrenci araştırma projesidir.

**Başlatma:** Windows'ta `NeuraScan-Baslat.bat` dosyasına çift tıkla; Linux ve macOS'ta `./baslat.sh` çalıştır. Python 3.11 ya da daha yenisi gerekir. İlk açılışta paketler iner, bu yüzden internet ister; sonra internetsiz çalışır. Model dosyan yoksa "Örnek hastayı aç" düğmesiyle hazır analizli iki çekime bakabilirsin.

**Neler var:** üç düzlemli ve 3B görüntüleyici; hacim, çap, odak, taraf ve orta hat ölçümleri; maskeyi elle düzeltme; girdi uyarıları; iki çekimin karşılaştırması ve zaman çizelgesi (hizalama ve yanıt kategorisi yok); model kararsızlığı haritası; radyolog değerlendirmesi (Uygun / Kısmen / Hatalı); PDF rapor ve JSON.

**Modelin sonucu:** Eğitimde hiç görmediği 55 BraTS2020 test hastasında ortalama Dice: tüm tümör 0,910 (%95 GA 0,895-0,924), çekirdek 0,825 (0,766-0,878), kontrast tutan 0,719 (0,641-0,790). Kontrast tutan bölgede 55 hastanın 9'unda Dice 0,5'in altında, bunların 5'inde sıfır. Bu, tek bir açık veri setinde yapılmış araştırma ölçümüdür; klinik doğrulama değildir. Ayrıntı: [model kartı](docs/MODEL_KARTI.md).

**Bilinen sınırlar**

- Klinik ya da dış veriyle doğrulama yok. Hacim ölçümünün hatası (cm³) henüz ölçülmedi.
- Yalnızca glioma vakalarıyla eğitildi; sağlıklı beyin ve başka hastalık görmedi.
- DICOM okumaz, hizalama ve kafatası çıkarma yapmaz.
- Takipte yalnızca sayılar karşılaştırılır; tümörün nerede değiştiğini söylemez.
- Giriş ekranı yoktur ve kayıtlı vakalar şifrelenmez.

Rehberler: [kod rehberi](docs/KOD_REHBERI.md) · [arayüz](docs/ARAYUZ.md) · [jüri demosu](docs/DEMO.md) · [model eğitimi](docs/MODEL_EGITIMI.md) · [Kaggle](docs/KAGGLE_REHBERI.md)

> Tıbbi cihaz değildir, teşhis amacıyla kullanılamaz. Yalnızca araştırma ve eğitim amaçlıdır.

## License

Code: [MIT](LICENSE) © 2026 Arda Furkan Deveci.

**Not covered by MIT:** the sample patient in [`backend/assets/sample/`](backend/assets/sample/README.md), the start screen picture in [`frontend/img/`](frontend/img/README.md) and the screenshots in `docs/img/` contain MR images from the Medical Segmentation Decathlon (Task01, `BRATS_306`) and are under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Changes made to them are listed in those folders; the screenshots add the program's own drawings. Bundled fonts and NiiVue keep their own licences (see the README in each folder).
