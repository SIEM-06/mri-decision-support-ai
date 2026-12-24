# NeuraScan AI: Brain MRI Decision Support

[![CI](https://github.com/SIEM-06/mri-decision-support-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/SIEM-06/mri-decision-support-ai/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-3D%20SegResNet-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A **local-only** decision-support prototype for brain MRI. Open the MRI as it comes out of the hospital (DICOM), measure the tumour, and see where it changed since the previous scan. Raw scans are aligned and skull-stripped on the computer itself; a 3D SegResNet segments glioma sub-regions from four MRI sequences; a browser-based workstation turns the mask into volumes, diameters and a fixed-template summary that the radiologist checks and can correct. The program itself sends no patient data anywhere.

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

**Updating from version 2:** close the old window, put the new files over the old ones (keep `data/`, `models/` and `.venv/`) and start as usual. The script notices the new package list and installs what is missing, so this one start needs internet. Stored cases stay and can be opened.

**Try it without a model:** press "Örnek hastayı aç" on the start screen. Two finished studies open; no model file and no upload are needed. To analyse your own scans, put `best_model.pt` in `models/` (the weights are not in git).

### What it does

- **Input:** a ZIP or folder with raw hospital DICOM, raw NIfTI, or four files that are already prepared like BraTS. The program lists the series, guesses which one is FLAIR, T1, T1ce and T2 and shows a preview; the user confirms. Prepared files are used unchanged
- **Preparation:** the sequences are laid on one another (rotation and shift only), the skull is removed by a small bundled network and everything is written on a 1 mm grid. An alignment that cannot be trusted stops the analysis instead of being used. Measurements: [`docs/HAZIRLIK_HATTI.md`](docs/HAZIRLIK_HATTI.md)
- **Input checks:** unreadable, misaligned or non-finite input is refused; thick slices, missing slices, unusual grids or near-empty sequences give a warning
- **Viewer** ([NiiVue](https://github.com/niivue/niivue)): three planes in radiological convention, mask as outline or fill, slice rail showing where the tumour is, contrast tools, ruler, 3D overview
- **Measurements:** volumes (cm³), separate foci, largest axial diameters of the whole tumour and of the enhancing part (mm), approximate side and midline crossing. The summary sentence comes from a fixed template (no LLM)
- **Correction:** the radiologist can redraw the mask with a brush; everything is measured again, and the model's own mask is kept
- **Model instability:** on request, the scan is segmented in four mirrored views and the places where the drawings differ are shown. This is not a confidence value
- **Follow-up:** two studies compared or opened side by side, and a timeline per patient
- **Change map:** the earlier scan is aligned to the later one and shows where the tumour grew, shrank or stayed, with the uncertainty of the tumour edge next to the numbers. If the two scans cannot be aligned convincingly there is no map, only the reason. No response category (RANO etc.) is derived. Measurements: [`docs/DEGISIM_HARITASI.md`](docs/DEGISIM_HARITASI.md)
- **Review and PDF:** verdict (Uygun / Kısmen / Hatalı) and note, Turkish PDF report
- **Exports:** JSON; FHIR R4 (no name, no patient label); DICOM SEG and DICOM SR on the original study, which the user hands over again for this. The DICOM files carry the patient's identity, as DICOM requires, and are always marked as unsigned. Details: [`docs/HASTANE_BICIMLERI.md`](docs/HASTANE_BICIMLERI.md)
- **Privacy of raw files:** original files lie in a temporary folder inside `data/cases/` and are deleted when the case is prepared, when the user cancels, after 60 minutes without confirmation, and when the program ends (after a crash, or when its window is simply closed: at the next start). Names from DICOM headers and the scan with the face are never stored in a case
- **Traceability:** each analysis stores the SHA-256 of the weights and of the input files, the code version, library versions and settings. Test scores are shown only for the weights they were measured on
- **Local only:** the server listens on 127.0.0.1, refuses requests from other web sites and makes no outbound request

FastAPI backend; plain HTML/CSS/JS frontend with no build step. Guide (Turkish): [`docs/ARAYUZ.md`](docs/ARAYUZ.md). Three-minute demo script: [`docs/DEMO.md`](docs/DEMO.md).

## The model and its results

These are the results of the published model (trained for version 2). Version 3 brings a new training recipe (missing sequences, stronger augmentation, better handling of the enhancing part), but **no model trained with it has been published here yet**, so it has no results.

A 3D SegResNet (MONAI) trained for 100 epochs on BraTS2020 (369 patients: 259 train / 55 validation / 55 test, split by patient). Results on the 55 held-out test patients, without test-time augmentation or post-processing:

| Region | Mean Dice | 95 % CI | Median | Dice < 0.5 | Dice = 0 | Median HD95 |
|---|---|---|---|---|---|---|
| Whole tumour (WT) | 0.910 | 0.895 to 0.924 | 0.923 | 0 / 55 | 0 / 55 | 3.61 mm |
| Tumour core (TC) | 0.825 | 0.766 to 0.878 | 0.915 | 6 / 55 | 0 / 55 | 3.32 mm |
| Enhancing tumour (ET) | 0.719 | 0.641 to 0.790 | 0.848 | 9 / 55 | 5 / 55 | 3.00 mm (52 patients) |

The intervals are bootstrap intervals of the group mean, not a confidence for one patient. For ET, HD95 is undefined in 3 patients (region missed or invented) and leaves them out. These are research measurements on one public glioma dataset, not clinical validation. Details: [`docs/MODEL_KARTI.md`](docs/MODEL_KARTI.md); raw files: [`results/segresnet_brats2020/`](results/segresnet_brats2020/).

### On another hospital (UCSF-PDGM)

The same model on 202 patients that are not part of BraTS 2021. Group and metric were fixed before the run. **Mean Dice over the three regions: 0.639 (95 % CI 0.602 to 0.677)**, against 0.818 on our own test patients.

| Region | All 202 | WHO grade 4 (103) | Grade 2 and 3 (99) |
|---|---|---|---|
| Whole tumour (WT) | 0.880 | 0.902 | 0.856 |
| Tumour core (TC) | 0.489 | 0.866 | 0.097 |
| Enhancing tumour (ET) | 0.549 | 0.817 | 0.271 |

The split by grade was made after seeing the result. In lower-grade tumours the model often marks small enhancing spots that are not there. The core score is also affected by a different label definition: non-enhancing tumour counts as core in BraTS 2020 but not in BraTS 2021, which UCSF appears to follow. Details: [`docs/MODEL_EGITIMI.md`](docs/MODEL_EGITIMI.md), section 12.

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

- `evaluate` reports Dice, HD95 and volume error (cm³) per region. Volume error was added after the published run, so **it has no result on the BraTS test patients yet**; [`notebooks/kaggle_degerlendirme.ipynb`](notebooks/kaggle_degerlendirme.ipynb) is there to measure it, and to compare with and without `--tta` on the validation patients.
- `--tta` (average over mirrored copies, 4x slower) and `--min-component-voxels N` (remove small blobs) are off by default; the workstation runs with both off.
- [`notebooks/kaggle_egitim.ipynb`](notebooks/kaggle_egitim.ipynb) runs the published recipe on a free Kaggle GPU, [`notebooks/kaggle_egitim_v3.ipynb`](notebooks/kaggle_egitim_v3.ipynb) the new one (`--recipe v3`) with the same test patients, and [`notebooks/kaggle_dis_dogrulama.ipynb`](notebooks/kaggle_dis_dogrulama.ipynb) tests a model on patients of another hospital (UCSF-PDGM). The last two notebooks have not been run on Kaggle yet.

## Known limits

- Not a medical device. No clinical validation. On another hospital's patients the scores were clearly lower, above all for tumours without contrast enhancement.
- Trained on glioma patients only. It has never seen a healthy brain or another disease.
- The enhancing tumour is the weakest region: in 5 of 55 test patients Dice was 0.
- Volume error on those 202 patients (median, absolute): whole tumour 4.2 cm³ (7.5 %), core 5.9 cm³, enhancing 0.6 cm³. Single patients were off by far more (whole tumour up to 142 cm³).
- The published model needs all four sequences; a study without one of them cannot be analysed with it.
- Preparation was tried on 9 real patients from two research archives, the change map on 12 real patients from one centre. No export from a Turkish hospital, no children and no real multi-frame ("enhanced") DICOM has been tried.
- The change map is the difference of two drawings. When the same head was segmented twice (second scan simulated), the model marked a clearly different region in about a quarter of the patients. Brain tissue also moves after surgery; a rigid alignment does not correct that.
- DICOM SEG and SR were checked with a DICOM validator, not with a real hospital archive (PACS). They cannot be made for multi-frame files or for series with missing, uneven or tilted slices.
- The series matching is a guess that the user must check.
- Side and midline are geometric approximations; no lobe names.
- One user on one computer: no login, and stored cases are not encrypted.

## Documentation

All guides are in Turkish.

| Guide | What it covers |
|---|---|
| [`docs/KOD_REHBERI.md`](docs/KOD_REHBERI.md) | **Code guide:** a tour of the codebase for beginners, file by file, with core concepts, a self-test and first changes to try |
| [`docs/ARAYUZ.md`](docs/ARAYUZ.md) | Using the workstation: running, models, warnings, correction, follow-up, API, known limits |
| [`docs/DEMO.md`](docs/DEMO.md) | Three-minute jury demo with the sample patient, likely questions and answers |
| [`docs/HAZIRLIK_HATTI.md`](docs/HAZIRLIK_HATTI.md) | From raw DICOM to the model: steps, measurements, privacy, limits |
| [`docs/DEGISIM_HARITASI.md`](docs/DEGISIM_HARITASI.md) | Change map: method, how exact it is, when it refuses |
| [`docs/HASTANE_BICIMLERI.md`](docs/HASTANE_BICIMLERI.md) | FHIR, DICOM SEG and SR: content, what was and was not tested |
| [`docs/MODEL_KARTI.md`](docs/MODEL_KARTI.md) | Model card, generated by `src.brats.model_card` from the result files |
| [`docs/MODEL_EGITIMI.md`](docs/MODEL_EGITIMI.md) | Training: BraTS, split, preprocessing, SegResNet, evaluation |
| [`docs/KAGGLE_REHBERI.md`](docs/KAGGLE_REHBERI.md) | Step by step on Kaggle: training and re-evaluating |
| [`docs/superpowers/`](docs/superpowers/) | Design documents of the workstation |

## Project structure

```
├── NeuraScan-Baslat.bat, baslat.sh   # start on Windows / Linux and macOS
├── backend/                 # FastAPI server: imports, cases, analysis job, correction, comparison, PDF
│   ├── interop/             #   FHIR R4, DICOM SEG and DICOM SR
│   └── assets/sample/       #   sample patient (CC BY-SA 4.0, not MIT)
├── frontend/                # workstation UI (plain HTML/CSS/JS + vendored NiiVue)
├── src/brats/               # 3D SegResNet: data, training, evaluation, prediction, orientation,
│                            #   measurements, stability, test statistics, external test, model card
├── src/prep/                # raw scans to model input: DICOM, series matching, alignment, skull stripping
├── src/change/              # change map between two dates
├── results/                 # result files of the published model (scores, split, history; no weights)
├── notebooks/               # Kaggle notebooks: training, re-evaluation, external test
├── docs/                    # guides (Turkish)
└── tests/                   # pytest suite, and tests/js for the frontend helpers
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
node --test tests/js/*.mjs      # frontend helpers, needs Node
```

`pytest -q -n 2` runs the tests side by side. Some tests are skipped when something optional is missing (the weights in `models/`, a real DICOM series, the official FHIR schema); `pytest -rs` lists them with the reason. The suite needs no real data and no graphics card: it uses synthetic heads and a barely trained checkpoint. One test runs a whole workflow and fails if anything tries to reach another computer. CI runs everything on Linux (Python 3.11 and 3.13) and Windows (3.13) on every push to `main` and every pull request.

## Roadmap

- [x] 3D SegResNet training and held-out evaluation on BraTS2020, with a model card
- [x] Radiologist workstation: viewer, measurements, review, PDF
- [x] Mask correction, separate foci, follow-up timeline, model instability map, provenance
- [ ] Volume-error evaluation (cm³) on the BraTS test patients (measured on UCSF only)
- [x] DICOM import, alignment and skull stripping for scans that are not in BraTS form
- [x] Change map: follow-up scans aligned to each other
- [x] FHIR R4, DICOM SEG and DICOM SR exports
- [ ] Training with the version 3 recipe and comparison with the published model (code and notebook ready)
- [x] External validation of the published model on another hospital's patients (UCSF-PDGM, 202 patients)
- [ ] Usability study with clinicians
- [ ] Lobe-level location (atlas)

## Tech stack

Python · PyTorch · MONAI · SimpleITK · pydicom · highdicom · nibabel · FastAPI · NiiVue · fpdf2 · pytest · GitHub Actions

---

## 🇹🇷 Türkçe özet

Beyin MR görüntülerini **tamamen yerelde** analiz eden bir karar destek prototipi. Hastaneden çıkan ham MR'ı (DICOM) açar, tümörü ölçer, önceki çekime göre nerede değiştiğini gösterir. Kendi eğittiğimiz 3D SegResNet, dört sekanstan glioma bölgelerini çizer; tarayıcıda açılan çalışma ekranı bunu hacme, çapa ve sabit şablonlu bir cümleye çevirir. Radyolog çizimi kontrol eder, gerekirse düzeltir. Program hasta verisini hiçbir dış servise göndermez.

**Neden bu proje:** Ablam beyin kanseri. Onun yaşadıklarını görmek bu projeye başlamamın sebebi: radyologların beyin tümörlerini daha hızlı ve tutarlı ölçüp takip etmesine yardımcı olacak araçlar geliştirmek istiyorum. Bu yazılım kimseye tanı koymaz, kimseyi tedavi etmez; herkesin öğrenebilmesi, denetleyebilmesi ve geliştirebilmesi için açık yürütülen bir öğrenci araştırma projesidir.

**Başlatma:** Windows'ta `NeuraScan-Baslat.bat` dosyasına çift tıkla; Linux ve macOS'ta `./baslat.sh` çalıştır. Python 3.11 ya da daha yenisi gerekir. İlk açılışta paketler iner, bu yüzden internet ister; sonra internetsiz çalışır. Model dosyan yoksa "Örnek hastayı aç" düğmesiyle hazır analizli iki çekime bakabilirsin. 2. sürümden güncelliyorsan eski pencereyi kapat, yeni dosyaları eskilerin üzerine koy (`data/`, `models/` ve `.venv/` kalsın); ilk açılış eksik paketleri indirir, vakaların durur.

**Neler var:** ham DICOM ya da NIfTI açma, sekansları eşleştirme, hizalama ve kafatası ayırma; üç düzlemli ve 3B görüntüleyici; hacim, çap, odak, taraf ve orta hat ölçümleri; maskeyi elle düzeltme; girdi uyarıları; iki çekimin karşılaştırması, değişim haritası (nerede büyüdü, nerede küçüldü) ve zaman çizelgesi (yanıt kategorisi yok); model kararsızlığı haritası; radyolog değerlendirmesi (Uygun / Kısmen / Hatalı); PDF rapor, JSON, FHIR, DICOM SEG ve SR.

**Modelin sonucu:** Eğitimde hiç görmediği 55 BraTS2020 test hastasında ortalama Dice: tüm tümör 0,910 (%95 GA 0,895-0,924), çekirdek 0,825 (0,766-0,878), kontrast tutan 0,719 (0,641-0,790). Kontrast tutan bölgede 55 hastanın 9'unda Dice 0,5'in altında, bunların 5'inde sıfır. Bu, tek bir açık veri setinde yapılmış araştırma ölçümüdür; klinik doğrulama değildir. Ayrıntı: [model kartı](docs/MODEL_KARTI.md).

**Bilinen sınırlar**

- Klinik doğrulama yok. Başka bir hastanenin (UCSF) 202 hastasında ortalama Dice 0,639'a düştü (kendi testimizde 0,818): tüm tümör 0,880, çekirdek 0,489, kontrast tutan 0,549. Derece 4 tümörlerde 0,902 / 0,866 / 0,817; kontrast tutmayan düşük dereceli tümörlerde çekirdek ve kontrast tutan bölgeye güvenilmez.
- Yalnızca glioma vakalarıyla eğitildi; sağlıklı beyin ve başka hastalık görmedi.
- Yeni (v3) eğitim tarifi hazır ama onunla eğitilmiş, ölçülmüş bir model henüz yok; yukarıdaki sonuçlar v2 modelinindir. O model dört sekansın dördünü de ister.
- Hazırlık 9, değişim haritası 12 gerçek hastada denendi; hepsi araştırma arşivlerinden. Türkiye'deki bir hastanenin dosyalarıyla denenmedi.
- Değişim haritası iki çizimin farkıdır. Model aynı başı ikinci kez işaretlediğinde (ikinci çekim yapay) hastaların yaklaşık dörtte birinde belirgin biçimde farklı bir bölge çizdi.
- DICOM SEG ve SR gerçek bir hastane arşivinde (PACS) denenmedi. Bu iki dosya hastanın kimliğini taşır.
- Giriş ekranı yoktur ve kayıtlı vakalar şifrelenmez.

Rehberler: [kod rehberi](docs/KOD_REHBERI.md) · [arayüz](docs/ARAYUZ.md) · [hazırlık hattı](docs/HAZIRLIK_HATTI.md) · [değişim haritası](docs/DEGISIM_HARITASI.md) · [hastane biçimleri](docs/HASTANE_BICIMLERI.md) · [jüri demosu](docs/DEMO.md) · [model eğitimi](docs/MODEL_EGITIMI.md) · [Kaggle](docs/KAGGLE_REHBERI.md)

> Tıbbi cihaz değildir, teşhis amacıyla kullanılamaz. Yalnızca araştırma ve eğitim amaçlıdır.

## Data and software we rely on

No training data is in this repository. If you use the model or the measurements, please cite the data they come from:

- **BraTS** (training and test of the model, BraTS2020):
  B. H. Menze et al., "The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS)", *IEEE Transactions on Medical Imaging* 34(10), 1993-2024 (2015), doi:10.1109/TMI.2014.2377694;
  S. Bakas et al., "Advancing The Cancer Genome Atlas glioma MRI collections with expert segmentation labels and radiomic features", *Scientific Data* 4, 170117 (2017), doi:10.1038/sdata.2017.117;
  S. Bakas et al., "Identifying the Best Machine Learning Algorithms for Brain Tumor Segmentation, Progression Assessment, and Overall Survival Prediction in the BRATS Challenge", arXiv:1811.02629 (2018)
- **Medical Segmentation Decathlon, Task01** (sample patient; tests of alignment and change map; CC BY-SA 4.0): M. Antonelli et al., "The Medical Segmentation Decathlon", *Nature Communications* 13, 4128 (2022), doi:10.1038/s41467-022-30695-9. Its images come from earlier BraTS challenges, so they are never used here as proof of accuracy
- **UPENN-GBM** (trials of preparation, change map and DICOM export; read from the NCI Imaging Data Commons, CC BY 4.0): S. Bakas et al., "The University of Pennsylvania glioblastoma (UPenn-GBM) cohort: advanced MRI, clinical, genomics, & radiomics", *Scientific Data* 9, 453 (2022), doi:10.1038/s41597-022-01560-7
- **ReMIND** (3 patients, trials of the preparation; read from the NCI Imaging Data Commons, CC BY 4.0)
- **MindGrab** (the bundled skull-stripping network, MIT): source, licence and paper in [`src/prep/weights/README.md`](src/prep/weights/README.md)

## License

Code: [MIT](LICENSE) © 2026 Arda Furkan Deveci.

**Not covered by MIT:** the sample patient in [`backend/assets/sample/`](backend/assets/sample/README.md), the start screen picture in [`frontend/img/`](frontend/img/README.md) and the screenshots in `docs/img/` contain MR images from the Medical Segmentation Decathlon (Task01, `BRATS_306`) and are under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Changes made to them are listed in those folders; the screenshots add the program's own drawings. Bundled fonts and NiiVue keep their own licences (see the README in each folder).
