# NeuraScan kod rehberi

Bu rehber, projenin **bütün kodunu** baştan sona okumak isteyen, Python'u bilen ama derin öğrenmeye ya da tıbbi görüntülemeye yeni başlayan biri için yazıldı. Her dosya için şunları bulacaksın: ne işe yaradığı, önemli fonksiyonları (ne girer, ne çıkar), bir iki "neden böyle?" tasarım kararı ve testlerinin nerede olduğu. Bir kavram (Dice, sliding window, affine...) ilk kez geçtiği yerde kısaca açıklanır.

> **Tıbbi cihaz değildir.** NeuraScan bir öğrenci araştırma projesidir. Teşhis ya da tedavi kararı için kullanılamaz. Eğitilmiş modelin ağırlığı repoda yoktur; ölçülen sonuçları [`MODEL_KARTI.md`](MODEL_KARTI.md) dosyasındadır.

Okurken kodu yanında açık tut. Rehberdeki her fonksiyon adı koddadır; Python tarafında `grep -n "def ad" -r src backend`, arayüzde `grep -n "ad" -r frontend/*.js` ile bulabilirsin.

İçindekiler

0. [Büyük resim](#0-büyük-resim)
1. [Klasör haritası](#1-klasör-haritası)
2. [Model tarafı: `src/brats/`](#2-model-tarafı-srcbrats)
3. [Sunucu: `backend/`](#3-sunucu-backend)
4. [Arayüz: `frontend/`](#4-arayüz-frontend)
5. [Testler](#5-testler)
6. [Kaggle defterleri](#6-kaggle-defterleri)
7. [CI (GitHub Actions)](#7-ci-github-actions)
8. [Kendini sına](#8-kendini-sına)
9. [Nereden başlamalı](#9-nereden-başlamalı)

---

## 0. Büyük resim

Projenin iki ayrı yarısı var:

- **Eğitim yarısı** (Kaggle'da, ekran kartıyla): BraTS veri setinden bir 3D model eğitilir, hiç görmediği test hastalarında ölçülür. Çıktısı `best_model.pt` ve `test_summary.json` dosyalarıdır.
- **Kullanım yarısı** (kendi bilgisayarında): Bu model dosyası `models/` klasörüne konur. Yerel sunucu dört MR dosyasını alır, modeli çalıştırır, ölçer, ekranda gösterir ve PDF yazar.

### Dört NIfTI dosyasından PDF'e: adım adım

1. **Dosya seçimi (tarayıcı).** `frontend/start.js` içindeki `assignFiles`, her dosyanın hangi sekans olduğunu adından çıkarır (`matchFiles` ve `sequenceFromName`, `format.js`). Aynı kurallar sunucuda `role_from_name` içindedir (`src/prep/series.py`); ikisini tek tablo sınar: `tests/sequence_names.json`. `submitUpload` dört dosyayı `POST /api/cases` adresine gönderir.
2. **Kapı kontrolü (sunucu).** `backend/security.py` isteğin gerçekten bizim sayfamızdan geldiğini denetler. Sonra `backend/app.py` içindeki `upload_case` bir model dosyası olduğuna bakar ve `CaseStore.create` çağrılır (`backend/cases.py`).
3. **Dosyaları okuma.** `backend/scans.py` içindeki `read_scan` dosyaya güvenmeden okur: önce boyut, sonra başlık, sonra veri. `clean_image` başlıktaki serbest metni (hasta adı olabilir) atar. Bozuk dosya, farklı boyut ya da NaN *hata*dır: vaka oluşmaz.
4. **Girdi uyarıları.** `backend/quality.py` içindeki `sequence_facts` ve `quality_warnings` olağan dışı durumları *uyarı* olarak listeler. Uyarı analizi durdurmaz.
5. **Vaka klasörü.** Her şey önce gizli bir `.yukleme-...` klasörüne yazılır, sonra tek hamlede `data/cases/<vaka no>/` adını alır. Durum: `queued`.
6. **Analiz işi.** `create_and_start` vakayı "meşgul" işaretler (`CaseStore.reserve`) ve arka planda bir thread açar: `CaseStore.analyze` → `_run_model`. Aynı anda tek analiz çalışır.
7. **Kaynak kaydı.** `_run_model` model dosyasının SHA-256 özetini alır ve `describe_run` ile kod sürümünü, kütüphaneleri ve girdi dosyalarının özetlerini kaydeder (`backend/provenance.py`).
8. **Model.** `src/brats/predict.py` içindeki `predict_case`:
   - `load_case` dört dosyayı okur, LPS düzenine çevirir ve normalize eder → `(4, H, W, D)` tensör;
   - `predict_regions` ağı hacim üzerinde pencere pencere kaydırır, sigmoid ile olasılığa çevirir, 0,5 eşiğiyle maske yapar;
   - `postprocess_regions` bölgeleri iç içe yapar (ET ⊂ TC ⊂ WT);
   - `save_on_grid_of` maskeyi dosyanın **kendi** düzenine geri çevirip `seg.nii.gz` olarak yazar.
9. **Ölçüm.** `src/brats/analysis.py` içindeki `analyze_segmentation` odakları ayırır; hacim, çap, taraf ve orta hattı hesaplar. `summary_sentence` bunlardan sabit şablonlu bir cümle kurar. Bu adımda yapay zekâ yoktur.
10. **Kayıt.** Sonuçlar `case.json` içine yazılır, durum `done` olur. Hata olursa durum `failed` olur, nedeni saklanır ve "Yeniden dene" çalışır.
11. **Ekran.** `frontend/app.js` içindeki `openCase` bitene kadar saniyede bir sorar. Bitince `showCase` paneli (`panel.js`), takibi (`followup.js`), model bölümünü (`quality.js`) ve görüntüyü (`viewer.js`) doldurur.
12. **Radyolog.** Çizimi değerlendirir (`PUT /review`) ya da fırçayla düzeltir (`PUT /correction`). Düzeltme varsa bundan sonra her yerde düzeltilmiş ölçüm geçerlidir (`backend/effective.py`); modelin maskesi saklı kalır.
13. **PDF.** `GET /api/cases/<id>/report.pdf` → `backend/report.py` içindeki `build_report`.

```mermaid
flowchart TD
    subgraph Tarayıcı["Tarayıcı (frontend/)"]
        A[4 NIfTI dosyası<br/>start.js]
        V[Vaka ekranı<br/>app.js, panel.js, viewer.js]
    end
    subgraph Sunucu["Sunucu (backend/)"]
        S[security.py<br/>yalnızca bizim sayfamız]
        B[CaseStore.create<br/>scans.py + quality.py]
        C[CaseStore.analyze<br/>provenance.py]
        D[(data/cases/&lt;id&gt;/<br/>case.json, seg.nii.gz)]
        F[compare.py, report.py, exports.py]
    end
    subgraph Model["Model (src/brats/)"]
        G[predict_case<br/>LPS'ye çevir → ağ → geri çevir]
        H[analyze_segmentation<br/>summary_sentence]
    end
    A -->|POST /api/cases| S --> B --> C --> G -->|maske| H --> D
    D -->|GET /api/cases/id| V
    V -->|düzeltme, değerlendirme| S
    D --> F -->|karşılaştırma, PDF, JSON| V
    K[[Kaggle: train → evaluate<br/>best_model.pt]] -.->|models/ klasörü| G
```

---

## 1. Klasör haritası

```
mri-decision-support-ai/
├── NeuraScan-Baslat.bat  Windows: çift tıkla başlat (ilk açılışta kurar)
├── baslat.sh             Linux / macOS için aynısı
├── src/brats/            Model tarafı
│   ├── data.py           Hasta klasörleri, train/val/test ayrımı, etiket ↔ bölge
│   ├── orientation.py    Eksen sırasını LPS'ye çevirme ve geri alma
│   ├── transforms.py     Dosyadan tensöre: okuma, normalize, veri çoğaltma
│   ├── model.py          SegResNet, checkpoint, kayan pencere, aynalı görünümler
│   ├── train.py          Eğitim döngüsü
│   ├── metrics.py        Dice, HD95, hacim
│   ├── evaluate.py       Test hastalarında ölçüm
│   ├── test_stats.py     Test sonuçlarının güven aralığı (bootstrap)
│   ├── model_card.py     Sonuç dosyalarından Türkçe model kartı
│   ├── postprocess.py    İç içe yapma, küçük parçaları silme
│   ├── predict.py        Tek hastada tahmin
│   ├── stability.py      Model kararsızlığı haritası
│   ├── analysis.py       Maskeden odak, hacim, çap, taraf, özet cümle
│   └── synthetic.py      Test ve demo için sahte BraTS verisi
├── backend/              FastAPI sunucusu (python -m backend)
│   ├── __main__.py       Sunucuyu başlatan komut
│   ├── app.py            HTTP uçları
│   ├── security.py       Başka sitelerin isteklerini reddetme, güvenlik başlıkları
│   ├── scans.py          Yüklenen NIfTI'yi güvenmeden okuma
│   ├── quality.py        Girdi uyarıları
│   ├── uploads.py        Çok sayıda dosyayı diske akıtma, ZIP açma
│   ├── imports.py        Ham çekim: seriler, önizleme, geçici klasörün ömrü
│   ├── preparation.py    Ham seriden vakanın görüntülerine (src/prep'i çalıştırır)
│   ├── change_maps.py    Değişim haritası işleri
│   ├── dicom_export.py   Vakanın çizimini DICOM SEG / SR olarak verme
│   ├── cases.py          Vaka klasörleri, analiz, düzeltme, değerlendirme, silme
│   ├── provenance.py     Sonuç hangi model, kod ve dosyadan geldi
│   ├── effective.py      Geçerli ölçüm: düzeltme varsa o, yoksa model
│   ├── compare.py        İki çalışmanın karşılaştırması
│   ├── exports.py        Zaman çizelgesi ve JSON
│   ├── model_info.py     Hangi model, hangi test sonucu
│   ├── report.py         PDF rapor
│   ├── sample.py         Örnek hastayı açma
│   ├── make_sample.py    Örnek hastayı yeniden üretme (normalde gerekmez)
│   ├── make_demo.py      Sahte veriyle demo model
│   └── assets/           PDF yazı tipleri; sample/ örnek hasta (CC BY-SA 4.0)
├── frontend/             Düz HTML/CSS/JS, derleme adımı yok (bölüm 4)
├── results/              Yayımlanan modelin sonuç dosyaları (ağırlık yok)
├── tests/                pytest testleri; tests/js/ arayüz hesaplarının testleri
├── notebooks/            Kaggle: eğitim ve yeniden ölçme defterleri
├── docs/                 Türkçe rehberler
├── .github/workflows/    CI
├── requirements.txt      Programın çalışması için gerekenler
└── requirements-dev.txt  Bunlara ek olarak test araçları
```

Çalışırken oluşan ama repoda olmayan klasörler: `models/` (model dosyaları), `data/cases/` (vakalar), `data/demo_case/` (örnek vaka), `runs/` (eğitim çıktıları).

---

## 2. Model tarafı: `src/brats/`

Önerilen okuma sırası: `data.py` → `orientation.py` → `transforms.py` → `model.py` → `train.py` → `metrics.py` / `evaluate.py` / `model_card.py` → `test_stats.py` → `postprocess.py` → `predict.py` → `analysis.py` → `stability.py`. `synthetic.py` küçük bir yan dosyadır, istediğin zaman bakabilirsin.

### 2.1 `data.py`: hastaları bulmak ve ayırmak

**Ne için?** Diskteki BraTS klasörlerini bulur, hastaları eğitim / doğrulama / test gruplarına ayırır ve maskedeki sayıları modelin öğrendiği üç bölgeye çevirir.

> **Kavram: NIfTI, voksel, voksel boyutu (spacing), affine.** MR çekimi 3 boyutlu bir sayı dizisidir; her hücresine **voksel** (3D piksel) denir. `.nii` / `.nii.gz` (NIfTI) dosyası bu diziyi ve bir başlığı saklar. Başlıktaki **voksel boyutu** bir vokselin milimetre cinsinden kenarlarıdır (BraTS'ta 1 × 1 × 1 mm). **Affine** 4×4'lük bir matristir: "dizideki (i, j, k) indeksi, tarayıcının koordinat sisteminde kaç milimetrede?" sorusunu cevaplar. Voksel boyutu da affine'in içindedir. **Yönelim (orientation)** ise dizinin eksenlerinin hastanın hangi yönüne doğru büyüdüğüdür; nibabel bunu `('L', 'P', 'S')` gibi üç harfle söyler: 0. eksen hastanın soluna (Left), 1. eksen arkasına (Posterior), 2. eksen yukarısına (Superior) doğru büyür. Neden önemli olduğu 2.12'de.

Önemli sabitler ve fonksiyonlar:

| Ad | Girdi → çıktı |
|---|---|
| `MODALITIES` | `("flair", "t1", "t1ce", "t2")`: modele giden kanal sırası |
| `REGIONS` | `("TC", "WT", "ET")`: modelden çıkan kanal sırası |
| `find_cases(data_dir)` | klasör → `[{"case_id", "image": [4 yol], "label": maske yolu}, ...]`, kimliğe göre sıralı |
| `split_cases(case_ids, val_fraction, test_fraction, seed)` | kimlik listesi → `{"train": [...], "val": [...], "test": [...]}` |
| `save_split` / `load_split` | ayrımı `split.json` olarak yaz / oku |
| `select_cases(cases, case_ids)` | listeden yalnızca istenen kimlikleri al |
| `brats_labels_to_regions(label)` | `(H, W, D)` etiket haritası (0, 1, 2, 4) → `(3, H, W, D)` TC/WT/ET maskeleri |
| `enforce_nesting(regions)` | ET'yi TC'nin, TC'yi WT'nin içine zorlar |
| `regions_to_brats_labels(regions)` | üç maske → tek etiket haritası (tersi) |

BraTS maskesindeki sayılar: 0 arka plan, 1 nekrotik çekirdek, 2 ödem ve kontrast tutmayan tümör, 4 kontrast tutan tümör (yeni sürümlerde 3). Üç bölge bunların birleşimidir: **TC** = 1 + 4, **WT** = 1 + 2 + 4, **ET** = 4. Yani bölgeler iç içedir.

> **Kavram: train / val / test ayrımı ve sızıntı (leakage).** *Train* hastalarından model öğrenir. *Val* hastalarıyla eğitim sırasında "en iyi epoch hangisi" seçilir. *Test* hastalarına yalnızca en sonda, bir kez bakılır. Bir hastanın verisi iki gruba birden düşerse model testte "daha önce gördüğü bir beyni" tanır ve skor olduğundan iyi çıkar. Buna **sızıntı** denir. Bu yüzden ayrım *hasta* bazındadır, kesit bazında değil.

**Neden böyle?**

- `split_cases` kimlikleri önce **sıralar**, sonra sabit bir `seed` ile karıştırır. Böylece dosyaların diskte hangi sırada bulunduğu sonucu değiştirmez; aynı seed her zaman aynı ayrımı verir. Ayrım `split.json` dosyasına yazılır ve eğitim yeniden başlarsa yeniden kullanılır, test hastaları hiç değişmez.
- `_case_from_folder` maskeyi `*_seg` adıyla arar, bulamazsa içinde "seg" geçen başka bir dosyaya bakar. Sebep kodun yorumunda: resmi BraTS2020'de en az bir vaka (355) maskeyi farklı adlandırmış.
- `enforce_nesting` neden var? Model üç bölgeyi birbirinden bağımsız tahmin eder; "çekirdek" dediği bir yeri "tümör" demeyebilir. İç içe olmayan voksel atılır, böylece kaydedilen maske ile raporlanan hacimler hep birbiriyle tutarlıdır.

**Testler:** `tests/test_brats_data.py` (eksik sekanslı klasörün atlanması, ayrımın tekrarlanabilir ve çakışmasız olması, etiket ↔ bölge dönüşümü, iç içe yapma).

### 2.2 `synthetic.py`: sahte veri

**Ne için?** Birkaç saniyede, BraTS klasör düzeninde *sahte* hastalar üretir: içi içe kürelerden oluşan bir "tümör", her sekansta farklı parlaklık. Tıbbi veri **değildir**; yalnızca kodun uçtan uca çalıştığını görmek için.

- `make_synthetic_dataset(out_dir, num_cases, shape, seed)` → klasör yolu. Her hasta için dört sekans ve `_seg` dosyası yazar.

**Neden böyle?** Affine bilerek BraTS gibi seçilmiştir (x ve y eksenleri ters, bir kaydırma var). Böylece yönelimle ilgili hatalar gerçek veriye geçmeden testlerde yakalanır.

**Kullanıldığı yer:** `tests/conftest.py` (bütün testlerin sahte veri seti), `backend/make_demo.py`.

### 2.3 `transforms.py`: dosyadan tensöre

**Ne için?** MONAI "transform" zincirleriyle dosyaları okur, modelin beklediği biçime getirir, eğitimde veriyi rastgele değiştirir (veri çoğaltma).

| Ad | Girdi → çıktı |
|---|---|
| `BratsLabelsToRegionsd` | sözlükteki `(1, H, W, D)` etiket → `(3, H, W, D)` bölge maskeleri (`brats_labels_to_regions` ile) |
| `LoadLPSd` | dosya yolları → LPS düzeninde `(C, H, W, D)` dizi; NaN, sonsuz değer ya da farklı boyut varsa `InputError` |
| `train_transforms(roi_size)` | eğitim zinciri: oku, normalize et, rastgele `roi_size` parça al, üç eksende rastgele ayna, parlaklık oynat |
| `eval_transforms(with_label=True)` | doğrulama / test / tahmin zinciri: LPS olarak oku, normalize et; **rastgelelik yok** |

`d` ile biten adlar (`LoadImaged`, `NormalizeIntensityd`...) MONAI'nin "sözlük" sürümleridir: `{"image": ..., "label": ...}` gibi bir sözlüğün belirtilen anahtarlarına uygulanırlar, böylece görüntü ve maske aynı rastgele kesiti / aynayı alır.

**Neden böyle?**

- **Normalize:** MR yoğunluklarının (CT'nin aksine) sabit bir birimi yoktur; aynı doku iki cihazda farklı sayı verir. `NormalizeIntensityd(nonzero=True, channel_wise=True)` her sekansı kendi içinde ortalama 0, standart sapma 1 yapar ve bunu **yalnızca beyin vokselleriyle** hesaplar (siyah arka planı saymaz).
- **Rastgele 3D kesit:** Bütün hacim (240×240×155) eğitimde ekran kartı belleğine sığmaz; her adımda `roi_size` boyutunda (varsayılan 128³) bir parça kesilir.
- **Ayna ve parlaklık:** Beyin kabaca simetriktir, aynalanmış beyin de geçerli bir beyindir. Az veriyle ezberlemeyi azaltır.
- **NaN neden hata?** Tek bir NaN ("sayı değil") voksel, normalizasyonda bütün sekansı NaN yapar. `NaN > 0.5` her yerde yanlıştır, yani model sessizce "tümör yok" derdi. Böyle dosya baştan reddedilir.

**Testler:** `tests/test_brats_orientation.py` (okuma, bozuk voksel, farklı boyut); `tests/test_brats_pipeline.py` zincirleri uçtan uca kullanır.

### 2.4 `model.py`: ağ, checkpoint, tahmin

**Ne için?** 3D SegResNet ağını kurar, kaydeder / yükler ve bütün bir hacmi parça parça tahmin eder.

> **Kavram: encoder-decoder ve residual blok.** SegResNet'in *encoder* kısmı hacmin çözünürlüğünü adım adım yarıya indirirken özellik haritası sayısını ikiye katlar: derin katmanlar daha geniş bir bölgeyi "görür". *Decoder* tekrar tam çözünürlüğe çıkar ve her seviyede encoder'ın özelliklerini ekler (skip connection), böylece ince sınırlar kaybolmaz. **Residual blok**, çıktıyı `girdi + öğrenilen değişiklik` olarak hesaplar. Blok hiçbir şey öğrenmese bile girdiyi aynen geçirir; bu, derin ağların eğitilebilir kalmasını sağlar.

> **Kavram: logit ve sigmoid.** Ağın ham çıktısı her voksel ve her bölge için bir sayıdır (**logit**), −∞ ile +∞ arasında. **Sigmoid** fonksiyonu `1 / (1 + e^(−x))` bunu 0 ile 1 arasına sıkıştırır; "bu voksel bu bölgeye ait olasılığı" gibi okunur. 0,5'ten büyükse "evet" denir. Bölgeler iç içe olduğu için (bir voksel hem WT hem TC olabilir) üç kanal birbirinden bağımsız sigmoid alır; tek seçim yaptıran softmax kullanılmaz.

> **Kavram: sliding-window (kayan pencere) tahmini.** Model 128³'lük parçalarla eğitildi ve bütün hacim belleğe sığmayabilir. Tahminde pencere hacim üzerinde üst üste binerek (`overlap=0.5`) kaydırılır, her pencere ayrı tahmin edilir, üst üste binen yerlerde sonuçların ortalaması alınır.

> **Kavram: TTA (test-time augmentation).** Tahmin sırasında taramanın aynalanmış kopyaları da modele verilir, her cevap geri aynalanıp ortalaması alınır. Model eğitimde aynalanmış beyin gördüğü için her ayna adil bir "ikinci görüş"tür. Maliyeti: 4 kat süre (orijinal + 3 eksen).

| Ad | Girdi → çıktı |
|---|---|
| `pick_device()` | CUDA varsa GPU, yoksa CPU |
| `build_model(init_filters=16)` | eğitilmemiş SegResNet (4 giriş, 3 çıkış kanalı). 16 ile yaklaşık 4,7 milyon ağırlık, 8 ile küçük test sürümü |
| `save_checkpoint(path, model, config, **extra)` | ağırlıklar + `config` (`init_filters`, `roi_size`...) + eğitim durumu → `.pt` dosyası |
| `load_checkpoint(path, device)` | `.pt` → `(eval modunda model, checkpoint sözlüğü)` |
| `mirrored_views(model, image, roi_size, device, ...)` | olasılıkları sırayla verir: önce çekimin kendisi, sonra 3 ayna görüntüsü (her biri geri aynalanmış). TTA ve kararsızlık haritası bunu kullanır |
| `predict_probabilities(model, image, roi_size, device, overlap, tta)` | `(4, H, W, D)` → `(3, H, W, D)` olasılık, CPU'da |
| `predict_regions(...)` | aynı, ama `> 0.5` ile evet/hayır maskesi |

**Neden böyle?**

- `save_checkpoint` önce `.tmp` dosyasına yazar, sonra `replace` ile asıl adı verir. Kaydetme yarıda kesilirse (Kaggle oturumu kapanırsa) eski dosya bozulmaz.
- Checkpoint `config` içinde `init_filters` ve `roi_size` taşır. `load_checkpoint` ağı bu ayarla yeniden kurar; tahmin aynı pencere boyutunu kullanır. Ağırlık dosyası kendi kendini anlatır, ayrı bir ayar dosyası gerekmez.
- `torch.load(..., weights_only=True)`: yalnızca sayı ve tensör okunur, dosyadan rastgele Python kodu çalıştırılamaz.
- TTA'da her aynalanmış tahmin, toplanmadan önce `torch.flip` ile **geri aynalanır**; yoksa sol yarının olasılığı sağ yarıya eklenirdi. `test_tta_mirrors_each_prediction_back_before_averaging` tam bunu sınar.

**Testler:** `tests/test_brats_model.py` (giriş/çıkış boyutu, checkpoint'in birebir aynı modeli geri vermesi, olasılıkların 0-1 arasında olması, TTA).

### 2.5 `train.py`: eğitim döngüsü

**Ne için?** Modeli eğitir, her epoch'ta doğrulama hastalarında ölçer, en iyiyi saklar. Komut: `python -m src.brats.train --data-dir <BraTS> --out-dir runs/segresnet`.

> **Kavram: Dice.** İki maskenin ne kadar örtüştüğünü ölçer: `Dice = 2 × |kesişim| / (|tahmin| + |gerçek|)`. 1 tam örtüşme, 0 hiç örtüşmeme. Beyin hacminin çok büyük kısmı tümör değildir; "her voksel sağlıklı" diyen bir model voksel doğruluğunda çok yüksek puan alır ama Dice'ı 0'dır. Bu yüzden hem kayıp fonksiyonu (`DiceLoss` = 1 − Dice'ın yumuşak bir türü) hem başarı ölçüsü Dice'tır.

| Ad | Girdi → çıktı |
|---|---|
| `train(data_dir, out_dir, epochs, roi_size, ..., resume, max_cases, max_hours)` | eğitim; `history` sözlüğünü döndürür |
| `_validate(model, loader, roi_size, device)` | doğrulama hastalarında bölge başına ortalama Dice `[TC, WT, ET]` |
| `main()` | komut satırı argümanlarını `train`'e aktarır |

`out_dir` içine yazılanlar: `split.json`, `best_model.pt` (en yüksek ortalama val Dice), `last_model.pt` (son epoch + optimizer durumu, `--resume` için), `history.json` (epoch başına kayıp, val Dice, öğrenme hızı, süre).

Her epoch: eğitim hastalarından rastgele parçalar → `loss_fn(model(image), label)` → geri yayılım → Adam adımı; sonra `_validate`; ortalama val Dice şimdiye kadarkinin en iyisiyse `best_model.pt` yazılır.

**Neden böyle?**

- Test hastaları bu dosyada **hiç yüklenmez**: `select_cases` yalnızca `train` ve `val` listelerini alır. `test_training_never_touches_test_patients` bunu sınar.
- Öğrenme hızı **kosinüs** eğrisiyle `lr`'den sıfıra doğru azalır: başta büyük, sonda küçük adımlar.
- **Karma hassasiyet (AMP)** yalnızca CUDA'da açılır (`GradScaler`, `autocast`): yaklaşık iki kat hız, yarı bellek.
- `--max-hours`: bir sonraki epoch süreye sığmayacaksa döngü kendiliğinden durur. Kaggle oturumu zorla kesilirse çıktı dosyaları kaybolabilir; düzgün durunca `last_model.pt` kalır ve `--resume` ile devam edilir.

**Testler:** `tests/test_brats_pipeline.py` (dosyaların yazılması, kaybın düşmesi, test hastalarına dokunulmaması, var olan `split.json`'un korunması, `--resume`, zaman bütçesi).

### 2.6 `metrics.py`: Dice, HD95, hacim

| Ad | Girdi → çıktı |
|---|---|
| `dice_per_region(pred, target)` | `(C, ...)` iki evet/hayır maske → kanal başına Dice listesi |
| `hd95_per_region(pred, target, spacing_mm)` | `(C, H, W, D)` iki maske + voksel boyutu → kanal başına HD95 (mm) |
| `region_volumes_cm3(regions, spacing_mm)` | `(3, H, W, D)` → `{"TC", "WT", "ET"}` cm³ |

> **Kavram: HD95.** Dice ne kadar *örtüştüğünü* söyler; HD95 sınırların birbirinden ne kadar *uzak* olduğunu. Bir maskenin sınırındaki her nokta için diğer maskenin sınırına en yakın uzaklık ölçülür (iki yönde de), bu uzaklıkların %95'lik değeri alınır. Birim milimetredir, düşük iyidir. En büyük değer yerine %95'lik değer alınır ki tek bir başıboş voksel sonucu belirlemesin.

**Neden böyle?**

- Boş maske kuralları açıkça yazılmıştır. Dice: bölge iki maskede de yoksa 1,0 (doğru olarak "yok" dedi), yalnızca birinde varsa 0,0. HD95: ikisinde de yoksa 0; yalnızca birinde varsa **NaN** (tanımsız). Tanımsız HD95 ortalamaya gizlice katılmaz, ayrıca sayılır (`evaluate.py`).
- Hacim `voksel sayısı × bir vokselin hacmi (mm³) / 1000` ile hesaplanır. Voksel boyutu dosyadan gelir; 1 mm varsayılmaz.

**Testler:** `tests/test_brats_metrics.py` (elle hesaplanmış Dice, kaydırılmış küpte milimetre cinsinden HD95, boş maske kuralları).

### 2.7 `evaluate.py`: dürüst son ölçüm

**Ne için?** Eğitilmiş modeli **test** hastalarında çalıştırır. Komut: `python -m src.brats.evaluate --data-dir ... --checkpoint .../best_model.pt --split .../split.json --out-dir .../eval`.

| Ad | Girdi → çıktı |
|---|---|
| `evaluate(data_dir, checkpoint, split_file, out_dir, subset="test", num_workers, tta, min_component_voxels)` | `<subset>_per_case.csv` (hasta başına Dice, HD95, tahmin edilen ve gerçek hacim) ve `<subset>_summary.json` (Dice, HD95 ve hacim hatası istatistikleri, kullanılan ayarlar) yazar; özeti döndürür |
| `_dice_stats(values)` | liste → `{mean, median, std, min}` |
| `_volume_error_stats(predicted, true)` | cm³ olarak işaretli ve mutlak hacim hatası |
| `_hd95_stats(values)` | liste → yalnızca sonlu değerlerden istatistik + `num_finite`, `num_undefined` |

**Neden böyle?**

- Özet dosyası ayarları da kaydeder (`tta`, `min_component_voxels`, `hd95_convention`). Bir sayıyı okuyan kişi onun hangi koşulda ölçüldüğünü bilir.
- Tanımlı HD95 değeri hiç yoksa ortalama `None` (JSON'da `null`) yazılır; JSON'da NaN yoktur ve uydurma bir sayı da yazılmaz.
- Voksel boyutu dosyanın kendi affine'inden (`lps_spacing`) okunur, çünkü transform zinciri bu bilgiyi düşürür.
- **Hacim hatası neden iki türlü?** İşaretli ortalamada fazla ve eksik çizimler birbirini götürebilir; mutlak hata her sapmayı sayar. Bu ölçüm yayımlanan sonuçtan sonra eklendi, bu yüzden henüz yayımlanmış bir hacim hatası sayısı yoktur. `notebooks/kaggle_degerlendirme.ipynb` bunu ölçmek içindir.

**Testler:** `tests/test_brats_evaluate.py` (istatistik fonksiyonları), `tests/test_brats_pipeline.py` (yalnızca test hastalarının ölçülmesi, ayarların kaydedilmesi).

### 2.8 `model_card.py`: model kartı

**Ne için?** `test_summary.json`, `history.json` ve (varsa) `split.json` dosyalarından Türkçe, tek sayfalık bir model kartı (`docs/MODEL_KARTI.md`) üretir: veri, ayrım, test sonuçları, kullanım amacı, sınırlar. Komut: `python -m src.brats.model_card --summary ... --history ... --out docs/MODEL_KARTI.md`.

- `build_model_card(summary, history, split, dataset)` → Markdown metni.
- `write_model_card(summary_path, history_path, out_path, split_path, dataset)` → dosya yolu.
- `ModelCardError`: dosya eksik ya da bozuksa fırlatılır; kart yazılmaz.

**Neden böyle?** Karttaki her sayı verilen dosyalardan kopyalanır. Özet `test` alt kümesine ait değilse (`_check_summary`) ya da eğitim geçmişi boşsa (`_check_history`) komut kartı yazmayı reddeder. Hasta başına sonuç dosyası da varsa güven aralığını ve kötü sonuçlu hasta sayısını `test_stats` ile ekler. HD95 olmayan eski bir özet için "HD95 yok" yazar, sayı uydurmaz. İlk eğitilen modelin kartı repoda `docs/MODEL_KARTI.md` olarak durur; kaynak dosyaları `results/segresnet_brats2020/` klasöründedir.

**Testler:** `tests/test_brats_model_card.py`.

### 2.9 `postprocess.py`: maskeyi temizlemek

**Ne için?** Model voksel voksel karar verdiği için tümörden uzakta birkaç tek başına voksel işaretleyebilir. Bu dosya küçük, kopuk parçaları silebilir.

| Ad | Girdi → çıktı |
|---|---|
| `remove_small_components(mask, min_voxels)` | 3D evet/hayır maske → `min_voxels`'ten küçük parçaları silinmiş yeni maske |
| `postprocess_regions(regions, min_component_voxels=0)` | `(3, H, W, D)` → iç içe yapılmış (ve istenirse temizlenmiş) `uint8` maskeler |

**Neden böyle?**

- Varsayılan **kapalıdır** (`0`): gerçek ama küçük bir lezyonu da silebilir. Yalnızca doğrulama hastalarında yararı görüldükten sonra açılmalı ve açıldığı raporlanmalıdır (`evaluate` bunu özete yazar).
- **26-komşuluk** kullanılır: yüzle, kenarla ya da köşeyle değen vokseller aynı parça sayılır. En cömert seçimdir, daha az voksel silinir.
- Sıra: önce iç içe yap, sonra her bölgeyi ayrı temizle, sonra yine iç içe yap. Docstring son adımın neden yalnızca bir "güvenlik ağı" olduğunu adım adım açıklar.

**Testler:** `tests/test_brats_postprocess.py`.

### 2.10 `predict.py`: tek hastada tahmin

**Ne için?** Bir hastanın dört dosyasını alıp maskeyi NIfTI olarak kaydeder. Hem komut satırından (`python -m src.brats.predict ...`) hem sunucudan (`backend/cases.py`) kullanılır.

| Ad | Girdi → çıktı |
|---|---|
| `load_case(image_paths)` | dört yol (`flair, t1, t1ce, t2`) → LPS düzeninde normalize edilmiş tensör |
| `save_on_grid_of(reference_path, lps_volume, out_path)` | LPS maskeyi referans çekimin düzenine çevirip kaydeder |
| `predict_case(checkpoint, image_paths, out_path, tta, min_component_voxels, progress)` | `{"output": yol, "volumes_cm3": {...}}`; `progress` "prepare" ve "model" adımlarını bildirir |

**Neden böyle?** Maske, girdi taramasının **kendi affine'iyle** kaydedilir; ITK-SNAP, 3D Slicer ya da NiiVue onu MR'ın tam üstüne oturtur. Sunucu varsayılan ayarları kullanır: TTA kapalıdır; küçük parça sınırı modelin kendi içindedir (v4.2'de 30 voksel), çünkü yayımlanan sonuç böyle ölçüldü.

**Testler:** `tests/test_brats_pipeline.py`, `tests/test_brats_orientation.py`.

### 2.11 `analysis.py`: maskeden ölçüme

**Ne için?** Etiket haritasını radyoloğun kullanabileceği sayılara ve bir cümleye çevirir. Yalnızca sayma ve uzaklık ölçmedir; yapay zekâ yoktur.

> **Kavram: bağlı bileşen (connected component).** Maskedeki tümör vokselleri birkaç ayrı küme oluşturabilir. Birbirine değen vokselleri aynı kümeye koyarsan her küme bir "bağlı bileşen" olur. Değme kuralını seçmek gerekir: burada yüz, kenar ya da köşe yeter (26-komşuluk: bir vokselin çevresindeki 26 voksel). `scipy.ndimage.label` her kümeye bir numara verir.

| Ad | Girdi → çıktı |
|---|---|
| `analyze_segmentation(labels, affine, brain_mask=None)` | etiket + affine → hacimler, `lesions` (odaklar), `specks` (çok küçük parçalar), çaplar, taraf, orta hat, kesit profili |
| `summary_sentence(analysis)` | bu sözlük → sabit şablonlu Türkçe cümle |
| `_pieces(mask)` | bağlı bileşenler, büyükten küçüğe |
| `_measure`, `_diameters`, `_longest_chord` | bir odağın en geniş aksiyel kesitinde çaplar |
| `_side(mask, first_index, midline)` | (taraf, orta hattı geçiyor mu) |
| `MIDLINE_FRACTION`, `MIN_LESION_CM3`, `MEASURABLE_MM` | 0,05 · 0,1 cm³ · 10 mm |

**Neden böyle?**

- **Çap neden odak başına?** İki ayrı odağın arasındaki boşluğu da ölçen bir "çap" anlamsızdır. Hacim bütün odakların toplamıdır; çap ve taraf en büyük odaktan gelir.
- **Kısa çap bir kiriştir:** uzun çapa dik, bölgenin içinden hiç çıkmayan en uzun çizgi. Nekrozun çevresinde halka gibi parlayan tümörde halkanın dıştan dışa ölçülebilmesi için, içteki nekrozdan geçmesine izin verilir.
- **0,1 cm³'ten küçük parçalar** odak olarak listelenmez ama silinmez: sayıları ve toplamları ekranda yazar, toplam hacimde kalırlar.
- **Orta hat** beynin sol-sağ sınırlarının ortasıdır. Kitle beyni itmişse yanlış olabilir; bu yüzden her yerde "yaklaşık" yazar.
- **Eski vakalar** `lesions` gibi yeni alanları içermez. Okuyan kod buna göre yazılmıştır.

**Testler:** `tests/test_brats_analysis.py`.

### 2.12 `orientation.py`: eksen sırası

> **Kavram: yönelim ve LPS.** Aynı beyin dosyaya farklı eksen sırasıyla yazılabilir: bir programda ilk indeks sola, başka birinde sağa doğru büyür. Dosya bozuk değildir; affine doğru yönü söyler. Ama ağ affine'i görmez, yalnızca sayı dizisini görür. BraTS dosyalarının hepsi **LPS** düzenindedir (Left, Posterior, Superior). Başka düzendeki bir çekim ağa dönmüş ya da aynalanmış görünür ve daha kötü çizilir.

- `to_lps(data, affine)` → LPS düzeninde dizi ve ona uyan affine.
- `from_lps(data, affine)` → tersi: maskeyi dosyanın kendi düzenine getirir.
- `lps_spacing(affine)` → LPS sırasıyla voksel boyutu.

**Neden böyle?** Yalnızca eksen çevirme ve yer değiştirme yapılır; hiçbir voksel yeniden hesaplanmaz (interpolasyon yok). Bu yüzden işlem birebir geri alınabilir. Hizalama (registrasyon) bundan farklıdır: orada iki çekim döndürülüp kaydırılarak üst üste getirilir. Bu projede hizalama yoktur.

**Testler:** `tests/test_brats_orientation.py` (gidip gelince aynı, sonuç kayıt düzeninden bağımsız).

### 2.13 `test_stats.py`: ortalama ne kadar kesin?

> **Kavram: bootstrap ve %95 güven aralığı.** 55 hastanın ortalama Dice'ı bir tahmindir; başka 55 hasta olsa biraz farklı çıkardı. Ne kadar farklı? Yeni hasta bulamayız, ama elimizdeki 55 sonuçtan **yerine koyarak** 55 tane çekebiliriz: bazı hastalar iki kez gelir, bazıları hiç gelmez. Bunun ortalamasını al, 20.000 kez tekrarla. Ortalamaların ortadaki %95'i güven aralığıdır.

- `test_stats(csv_path)` → bölge başına ortalama, `ci95`, medyan, 0,5'in altındaki ve tam 0 olan hasta sayısı, tek tek değerler.

**Neden böyle?** Tohum sabittir (`SEED = 2026`), aynı dosya her bilgisayarda aynı aralığı verir. Aralık **grup** hakkındadır: "bu hastada %x eminiz" demek değildir. Bu yüzden yanında kötü sonuç alan hasta sayısı da verilir.

**Testler:** `tests/test_test_stats.py`.

### 2.14 `stability.py`: model kararsızlığı

> **Kavram: oylama.** Model aynı çekimi dört kez çizer: olduğu gibi ve üç eksende aynalanmış. Her voksel için dört "oy" vardır. Dördü aynıysa 0, biri farklıysa 1, ikiye ikiyse 2 yazılır.

- `disagreement(views)` → 0/1/2 haritası.
- `stability_map(checkpoint, image_paths, out_path, progress)` → haritayı kaydeder; bölge başına en az ve en çok hacmi döndürür.

**Neden böyle?** Aynalanmış beyin yine aynı beyindir, yani çizimin değişmemesi gerekir. Değiştiği yer, modelin önemsiz bir şeye duyarlı olduğu yerdir. Ama bu bir **güven ölçüsü değildir**: model dört görünümde de aynı hatayı yapabilir. O yüzden ekranda "güven" değil "kararsızlık" yazar.

**Testler:** `tests/test_brats_orientation.py` (`test_stability_map_describes_the_four_mirrored_views`, `test_disagreement_counts_the_minority_of_votes`).

---

## 3. Sunucu: `backend/`

Önerilen okuma sırası: `model_info.py` → `provenance.py` → `scans.py` → `quality.py` → `cases.py` → `effective.py` → `compare.py` → `exports.py` → `report.py` → `security.py` → `app.py` → `__main__.py` → `sample.py`.

### 3.1 `model_info.py`: hangi model, ne söylenecek

| Ad | Girdi → çıktı |
|---|---|
| `find_model(models_dir)` | sıra: `NEURASCAN_MODEL` ortam değişkeni → `best_model.pt` → `demo_model.pt`; yoksa `None` |
| `describe_model(models_dir)` | ad, epoch, `sha256`, demo mu, test sonuçları (`test_dice`, `test_hd95`, `test_stats`, `test_unverified`) |
| `published_scores(sha256)` | `results/` altında bu özete ait sonuç varsa onu verir |

**Neden böyle?** "Ölçülmemiş başarı iddia etme" kuralı burada uygulanır. Bütün eğitilmiş modellerin adı `best_model.pt` olabilir, yani ad hiçbir şeyi kanıtlamaz. Sonuç, dosyanın **özetine** bağlıdır. Yanındaki özet dosyası hangi modelle ölçüldüğünü yazmıyorsa sonuç "doğrulanamadı" uyarısıyla görünür; başka bir modeli yazıyorsa hiç görünmez.

**Testler:** `tests/test_model_info.py`, `tests/test_workflow.py`.

### 3.2 `provenance.py`: sonuç nereden geldi?

> **Kavram: SHA-256 özeti (hash).** Bir dosyadan hesaplanan 64 karakterlik parmak izi. Dosyada tek bir bit değişse özet bambaşka olur. İki dosyanın aynı olduğunu, dosyaları göndermeden anlamanın yoludur.

- `sha256_file(path)` → dosyanın özeti.
- `describe_run(case_dir, model_sha256, settings)` → modelin ve dört girdinin özeti, program sürümü, git commit'i, kütüphane sürümleri, cihaz, ayarlar.

**Neden böyle?** PDF'teki bir sayıya altı ay sonra bakan biri "bunu hangi model, hangi kod, hangi dosyadan üretti?" diye sorabilmeli. `_run_model` özeti tahminden önce **ve** sonra alır: dosya o sırada değiştiyse sonuç kaydedilmez.

**Testler:** `tests/test_workflow.py` (`test_provenance_names_weights_code_and_inputs`).

### 3.3 `scans.py`: dosyayı güvenmeden okumak

- `copy_limited` yüklemeyi parça parça diske yazar; en fazla 400 MB.
- `read_scan(path, label)` → `Scan(data, affine)` ya da kullanıcıya gösterilecek `ScanError`.
- `clean_image(scan)` → yepyeni başlıklı NIfTI.
- `onto_grid(scan, shape, affine)` → düzeltme maskesini vakanın eksen düzenine çevirir; yeniden örnekleme gerekiyorsa reddeder.

**Neden böyle?** Küçücük bir `.gz` dosyası açılınca gigabaytlarca veri çıkarabilir ("gzip bombası"). Bu yüzden önce başlık okunur, sonra başlığın söylediğinden fazla veri gelirse okuma durur. NIfTI başlığındaki serbest metin alanlarında hasta adı bulunabildiği için yalnızca vokseller ve konum saklanır.

**Testler:** `tests/test_server_safety.py`.

### 3.4 `quality.py`: girdi uyarıları

| Ad | Girdi → çıktı |
|---|---|
| `input_problem(arrays)` | NaN, sonsuz değer ya da aynı görüntünün iki kez yüklenmesi → hata metni, yoksa `None` |
| `sequence_facts(image, data)` | bir sekansın boyutu, voksel boyutu, affine'i, boş mu, sabit mi |
| `quality_warnings(facts)` | `[{"code", "level": "warn" \| "strong", "message"}]` |

Uyarı kodları: `affine_mismatch`, `empty`, `constant` (güçlü); `spacing`, `shape` (normal).

**Neden böyle?** "Hata" ile "uyarı" bilerek ayrılmıştır. Hatada analiz yapılamaz. Uyarıda yapılır ama radyolog nedenini görür. Yönelim uyarısı yoktur, çünkü çekim modelden önce LPS'ye çevrilir. `_group` aynı uyarıyı paylaşan sekansları tek satırda toplar.

**Testler:** `tests/test_quality.py`, `tests/test_followup.py`.

### 3.5 `cases.py`: vakalar

**Ne için?** Her vaka bir klasördür; veritabanı yoktur. Bu dosya klasörleri oluşturur, okur, günceller, siler ve analizi yürütür.

| Ad | Ne yapar |
|---|---|
| `CaseStore.create(name, uploads, patient, study_date)` | dört dosya → yeni vaka (`queued`); sorun varsa `CaseError` |
| `reserve`, `analyze`, `_run_model`, `requeue` | analizi başlat, yürüt, başarısızsa yeniden dene. `analyze` hata fırlatmaz, sonucu vakaya yazar |
| `start_stability`, `compute_stability` | kararsızlık haritası |
| `save_correction`, `delete_correction` | düzeltilmiş maskeyi kaydet ve ölç; modele dön |
| `set_review`, `set_meta`, `delete` | değerlendirme, etiket ve tarih, silme |
| `get`, `all`, `list`, `case_dir` | okuma; `case_dir` kimliği doğrular |
| `measure(labels, affine, flair_path)` | maske → (ölçümler, özet cümle) |

**Neden böyle?**

- **Yarım vaka olmaz.** `create` her şeyi gizli bir klasöre yazar ve sonunda tek hamlede adını değiştirir. Silme tersini yapar. `case.json` da geçici dosyaya yazılıp yer değiştirir.
- **Çökmeden sonra toparlanma.** `_recover` açılışta yarım klasörleri temizler ve yarıda kalan analizi `failed` yapar; yoksa ekran sonsuza kadar beklerdi.
- **Kimlik deseni** (`_ID_PATTERN`) yalnızca küçük harf, rakam ve tireye izin verir; `..` ile klasörün dışına çıkılamaz.
- **İki kilit.** `_analysis_lock`: aynı anda tek 3D hesap (ikisi belleği tüketir). `_file_lock`: `_update`, `case.json`'u kilit içinde yeniden okuyup yazar; analiz sürerken radyoloğun yazdığı etiket kaybolmaz.
- **İlerleme bellekte durur** (`_live`). Ekranda bir an görünecek bilgi için diske yazmaya gerek yoktur.
- **Modelin maskesi hiç değişmez.** Düzeltme ayrı dosyadadır (`seg_corrected-<n>.nii.gz`). Her kayıt yeni bir dosyadır ve hangisinin geçerli olduğu `case.json`'da yazar; kayıt sırasında çökme olsa da maske ile sayılar ayrı düşmez. Eski değerlendirmeler de silinmez, `reviews` listesine geçer.
- **Eski dosyalar.** Sonradan eklenen alanlar `_DEFAULTS` ile tamamlanır.

**Testler:** `tests/test_backend.py`, `tests/test_followup.py`, `tests/test_workflow.py`, `tests/test_server_safety.py`.

### 3.6 `effective.py`: geçerli ölçüm

Üç küçük fonksiyon: `effective_analysis`, `effective_summary`, `measurement_source`. Düzeltme varsa düzeltilmiş ölçümü, yoksa modelinkini verir.

**Neden ayrı dosya?** Karşılaştırma, zaman çizelgesi, PDF ve JSON aynı kuralı kullanmalı. Kural tek yerde durursa biri unutulamaz.

### 3.7 `compare.py`: takip karşılaştırması

| Ad | Girdi → çıktı |
|---|---|
| `compare_cases(earlier, later)` | iki vaka → hacim ve çap değişimleri, gün sayısı, `cautions`, şablon cümle; uygun değilse `CompareError` |
| `order_pair(current, other)` | `(önceki, sonraki)`: iki tarih de varsa tarihler karar verir |
| `compare_sentence(result)`, `signed`, `percent_text` | metinler |

**Neden böyle?**

- İki tarama **hizalanmaz**. Bu yüzden değişimin *yeri* ya da RANO gibi bir kategori çıkarılmaz; bu not her sonuçla gönderilir.
- Önceki hacim 0 ise yüzde tanımsızdır: "yeni" ya da "—" yazar, sıfıra bölünmez.
- `cautions`, farkın gerçek olmayabileceği nedenleri listeler: taraf değişti, ölçüm kaynağı farklı, model farklı, fark küçük. "Küçük" sınırı klinik değildir: aynı çekimin aynalanmış kopyalarında gördüğümüz oynamanın biraz üstüdür.
- `same_model` özetle karar verir. Özet yoksa emin olunamaz ve `None` döner.

**Testler:** `tests/test_compare.py`, `tests/test_followup.py`.

### 3.8 `exports.py`: zaman çizelgesi ve JSON

- `timeline(cases, patient)` → aynı etiketli bitmiş vakalar, tarihe göre; tarihsizler ayrı.
- `export_case(case)` → ölçümler, modelin kendi ölçümü, kaynak bilgisi, değerlendirmeler.

**Testler:** `tests/test_workflow.py`.

### 3.9 `report.py`: PDF

| Ad | Ne yapar |
|---|---|
| `build_report(case, case_dir, comparison=None)` | PDF baytları |
| `load_key_slice`, `render_panel` | çapın ölçüldüğü kesit; FLAIR ve T1ce, sınırsız ve sınırlı |
| `volume_table`, `lesion_table`, `model_table` | tablolar |
| `source_sentence`, `model_sentences`, `provenance_line` | sayıların kaynağını ve sınırını söyleyen cümleler |
| `_choose_layout` | blokları en az sayfaya, en büyük görüntüyle yerleştirir |

**Neden böyle?**

- Rapor bir **blok** listesidir ve hiçbir blok ikiye bölünmez; tablo bir sayfada, başlığı öbüründe kalmaz.
- Görüntü **radyolojik gösterimdedir**: hastanın sağı görüntünün solunda.
- Repodaki DejaVu yazı tipi kullanılır, çünkü "ş, ğ, ı, ³, ×" standart PDF yazı tiplerinde yoktur. Çizilemeyen karakter kaybolmaz, "□" olur.
- Test sonuçlarının yanında hep "grup sonucudur, bu hastanın güveni değildir" yazar.

**Testler:** `tests/test_report.py`, `tests/test_model_info.py`.

### 3.10 `security.py`: başka siteleri dışarıda tutmak

> **Kavram: Host ve Origin.** Sunucu yalnızca `127.0.0.1`'i dinler, yani ağdan kimse ulaşamaz. Ama aynı tarayıcıda açık başka bir site, tarayıcına "127.0.0.1:8000'e istek at" diyebilir. İki tarayıcı başlığı bunu ele verir. **Host:** isteğin hangi ada yapıldığı. Kötü bir site kendi adını 127.0.0.1'e yönlendirse bile (DNS rebinding) Host'ta kendi adı yazar. **Origin:** isteği hangi sayfanın gönderdiği.

- `ALLOWED_HOSTS` + `TrustedHostMiddleware`: yabancı Host reddedilir.
- `LocalOnlyMiddleware`: yabancı Origin'den gelen yazma istekleri 403 alır; çok büyük gövde 413 alır; her yanıta güvenlik başlıkları eklenir.
- `PAGE_POLICY` (Content-Security-Policy): sayfanın yalnızca kendi sunucumuzdan dosya yüklemesine izin verir.

**Neden böyle?** Bu koruma olmasa, açık duran herhangi bir web sayfası vakaları okuyabilir ya da silebilirdi. Bu bir giriş sistemi değildir: bilgisayarı kullanan herkes vakaları görür.

**Testler:** `tests/test_server_safety.py`, `tests/test_workflow.py` (`test_a_full_workflow_never_leaves_this_computer` bütün akışı çalıştırır ve dışarıya bağlantı denenirse hata verir).

### 3.11 `app.py`: HTTP uçları

FastAPI uygulamasını kurar; bütün uçlar `create_app` içindedir. Uçların listesi: [`ARAYUZ.md`](ARAYUZ.md#nasıl-çalışıyor).

**Neden böyle?**

- `create_app(..., background=False)`: testlerde analiz aynı thread'de biter ve sonuç hemen okunur. Klasörler de parametredir; testler gerçek verine dokunmaz.
- Hatalar tek yerde HTTP koduna çevrilir: `CaseError` 400, `CaseNotFound` 404, `CaseBusy` 409, disk dolu 507.
- `Review` ve `CaseMeta` Pydantic modelleridir: `verdict` yalnızca `"ok"`, `"partial"`, `"wrong"` olabilir; bilinmeyen alan 422 alır.
- `frontend/` **en son** bağlanır; `/api/*` yolları önce eşleşir.

**Testler:** `tests/test_backend.py`, `tests/test_workflow.py`.

### 3.12 `__main__.py`: başlatma

`python -m backend [--port 8000] [--no-browser]`. Sunucuyu yalnızca `127.0.0.1`'de başlatır, hazır olunca tarayıcıyı açar. Vaka klasörünü işletim sistemi kilidiyle tutar; program zaten çalışıyorsa ikinci kopya açılmaz. Yoksa ikincisi, birincinin süren analizini "çökmeden kalma" sanıp başarısız işaretlerdi. Program çökerse kilit kendiliğinden kalkar.

### 3.13 `sample.py`, `make_sample.py`, `make_demo.py`

- `sample.py`: `open_sample` örnek hastanın iki çekimini hazır maskelerle açar. İkinci çekim o anda üretilir: `shrink_lesion` tümör bölgesini düzgün biçimde büzer. Gerçek bir takip değildir ve adı bunu söyler. Ölçümler yine normal kodla yapılır.
- `make_sample.py`: örnek dosyaları açık veriden ve gerçek modelle yeniden üretir. Kullanıcının çalıştırması gerekmez.
- `make_demo.py`: `python -m backend.make_demo`, 16 sahte hastayla küçük bir model eğitir. Hasta verisiyle eğitilmemiştir; ekran ve PDF kırmızı uyarı gösterir.

**Testler:** `tests/test_workflow.py` (örnek hasta). `make_demo` ve `make_sample` için test yoktur.

### 3.14 Ham çekim: `uploads.py`, `imports.py`, `preparation.py`

- `receive_files` yüklenen dosyaları belleğe almadan diske akıtır ve onlara kendi verdiği adları koyar (`000001.bin`). `sort_files` türü addan değil içerikten anlar.
- `ImportStore` geçici klasörlerin sahibidir: `open` serileri bulur ve rolleri tahmin eder, `take` onaylanan yüklemeyi vakaya devreder, `sweep` süresi dolanı siler.
- `prepare_raw` hazırlık hattını çalıştırır; `describe` vakanın `preparation` alanını yazar.

**Neden böyle?** Ham dosyada hastanın adı ve yüzü vardır. Tek bir sahibi olan geçici klasör, her sonda silindiğini sınamayı kolaylaştırır. Ayrıntı: [`HAZIRLIK_HATTI.md`](HAZIRLIK_HATTI.md#gizlilik).

**Testler:** `tests/test_imports.py`.

### 3.15 `change_maps.py` ve `dicom_export.py`

- `ChangeMaps.request` iki vakanın haritasını başlatır. Anahtar iki kimlikten ve iki çizimin sürümünden türer; çizim düzeltilince eski harita bulunamaz. İş, analizle aynı kilidi kullanır: ikisi aynı anda çalışmaz.
- Hesap kopyalar üzerinde yapılır. Bitince anahtar yeniden hesaplanır; bu arada vaka silinmiş ya da düzeltilmişse sonuç atılır.
- `find_source` yeniden seçilen çekimin vakanın kaynağı olduğunu konum ve gri değerlerle denetler. Hasta kimliğini kanıtlamaz: [`HASTANE_BICIMLERI.md`](HASTANE_BICIMLERI.md#özgün-çekim-neden-yeniden-seçiliyor).

**Testler:** `tests/test_change_and_dicom_api.py`.

---

## 4. Arayüz: `frontend/`

Derleme adımı yoktur: tarayıcı `index.html`'i açar, o da CSS dosyalarını ve `app.js`'i yükler. JavaScript dosyaları ES modülüdür; biri diğerini `import` ile çağırır.

| Dosya | Görevi |
|---|---|
| `index.html` | Dört ekran (`view-start`, `view-progress`, `view-failed`, `view-case`) ve diyaloglar |
| `app.js` | Hangi ekran açık, vakadan güvenle çıkma, rapor, silme, klavye |
| `start.js` | Açılış ekranı: örnek hasta, yükleme, kayıtlı vakalar |
| `panel.js` | Sağ panel: bulgular, ölçümler, uyarılar, değerlendirme, çalışma bilgisi |
| `followup.js` | Karşılaştırma ve zaman çizelgesi |
| `quality.js` | Model sonuçları ve kararsızlık |
| `charts.js` | İki SVG grafik |
| `format.js` | Ekrana dokunmayan küçük hesaplar: sayı, tarih, sıralama |
| `common.js` | Ortak durum (`state`) ve sunucuyla konuşan `api` |
| `viewer.js` | Görüntü tarafının yönetimi: maske, cetvel, düzeltme, yan yana görünüm |
| `viewer-pane.js` | Tek görüntü alanı: çekimi NiiVue çizer, maske ve çizgiler üstteki 2D tuvaldedir |
| `viewer-rail.js` | Kesit şeridi |
| `viewer-3d.js` | 3B görünüm (kendi küçük WebGL2 çizicimiz) |
| `viewer-volumes.js` | Açık vakanın çekimlerini bellekte tutar |
| `viewer-core.js` | Ekransız görüntü hesapları: kesit alma, sınır çizgisi, fırça, yüzey |
| `app.css`, `viewer.css` | Görünüm |
| `vendor/niivue.js` | NIfTI görüntüleyici kütüphanesi (yerel kopya) |

**Neden böyle?**

- **Hesap ve ekran ayrı.** `format.js` ve `viewer-core.js` sayfaya dokunmaz. Bu yüzden tarayıcı açmadan, düz Node ile test edilir.
- **Adres çubuğu durumu tutar.** Açık vaka `#/vaka/<id>` olarak yazılır; sayfayı yenileyince aynı vakaya dönülür.
- **Geç gelen cevap atılır.** Cevap gelene kadar başka vakaya geçildiyse sonuç kullanılmaz (`state.caseId !== caseId`, `state.loadToken`).
- **Maske neden NiiVue katmanı değil?** Çizgiler ve fırça sık değişir. Ayrı 2D tuvalde çizmek hızlıdır, yakınlaştırınca çizgi keskin kalır.
- **Kaydedilmemiş iş sorulur.** Değerlendirme ya da düzeltme kaydedilmeden vakadan çıkarken uyarı çıkar.
- **Tarih elle bölünür** (`dateTr`): `new Date("2026-02-21")` bazı saat dilimlerinde bir önceki günü gösterebilir.
- **Grafiklerde maske renkleri kullanılmaz:** "tüm tümör", "ödem katmanı" ile aynı şey değildir.

**Testler:** `tests/js/format.test.mjs`, `tests/js/viewer-core.test.mjs` (`node --test tests/js/*.mjs`). `tests/test_frontend.py` sayfanın dışarıdan bir şey yüklemediğini ve betiklerin aradığı öğelerin var olduğunu denetler. Tarayıcıda çalışan otomatik bir test yoktur.

---

## 5. Testler

```bash
pip install -r requirements-dev.txt
pytest -q
node --test tests/js/*.mjs
```

`models/` klasöründe model yoksa bir Python testi atlanır. Testler ekran kartı istemez, çünkü `tests/conftest.py` iki ortak fikstür (fixture) sağlar:

- `fake_brats_dir`: 8 sahte hasta, 32³ boyutunda.
- `tiny_checkpoint`: bu veriyle 1 epoch eğitilmiş küçük bir model. Neredeyse hiç öğrenmemiştir ama bütün hattı çalıştırmaya yeter.

| Test dosyası | Sınadığı kod |
|---|---|
| `test_brats_data.py`, `test_brats_model.py`, `test_brats_metrics.py`, `test_brats_postprocess.py`, `test_brats_analysis.py`, `test_brats_model_card.py` | adındaki `src/brats/` dosyası |
| `test_brats_orientation.py` | `orientation.py`, `transforms.py`, `stability.py` |
| `test_brats_pipeline.py` | `train.py`, `evaluate.py`, `predict.py` uçtan uca |
| `test_brats_evaluate.py`, `test_test_stats.py` | özet istatistikler, güven aralığı |
| `test_backend.py` | yükleme, analiz, değerlendirme, rapor |
| `test_followup.py`, `test_compare.py` | karşılaştırma, etiket ve tarih, silme |
| `test_workflow.py` | düzeltme, kararsızlık, kaynak kaydı, zaman çizelgesi, örnek hasta, çevrimdışı çalışma |
| `test_server_safety.py` | bozuk dosya, dolu disk, yeniden başlatma, yabancı siteler |
| `test_quality.py`, `test_model_info.py`, `test_report.py` | adındaki `backend/` dosyası |
| `test_frontend.py` | sayfanın tarayıcısız denetimi |
| `js/*.test.mjs` | `format.js`, `viewer-core.js` |

Testlerin adları birer cümledir (`test_training_never_touches_test_patients`). Bir testi okumak, kodun hangi davranışı *söz verdiğini* öğrenmenin en hızlı yoludur.

---

## 6. Kaggle defterleri

- `notebooks/kaggle_egitim.ipynb` eğitimi yürütür: ekran kartı kontrolü → repoyu indir → veriyi bul → varsa önceki oturumdan devam → kısa deneme → asıl eğitim (`--epochs 100 --resume --max-hours 8`) → grafikler → test ölçümü → model kartı ve zip.
- `notebooks/kaggle_degerlendirme.ipynb` eğitim yapmaz. Var olan modeli aynı hasta ayrımıyla yeniden ölçer: normal ve TTA, ayrıca hacim hatası. TTA kararı doğrulama hastalarına bakılarak verilir; test hücresi `RUN_TEST = True` yapılmadan çalışmaz. **Bu defterin sonucu henüz yok.**

**Neden böyle?** Defterler `python -m src.brats...` komutlarını çağırır; mantığın tek kaynağı `src/brats/` kalır. Adım adım anlatım: [`KAGGLE_REHBERI.md`](KAGGLE_REHBERI.md).

---

## 7. CI (GitHub Actions)

`.github/workflows/ci.yml`: `main` dalına her push'ta ve her pull request'te testleri üç makinede çalıştırır: Linux'ta Python 3.11 ve 3.13, Windows'ta 3.13. PyTorch'un CPU sürümü önce kurulur; yoksa Linux'ta gigabaytlarca ekran kartı kütüphanesi inerdi. Linux'ta JavaScript testleri de çalışır.

---

## 8. Kendini sına

Cevapların hepsi kodda. Önce kendin bul, sonra en alttaki cevaplara bak.

1. Modele giden dört sekansın kanal sırası nedir ve eğitimden sonra neden değiştirilmemelidir? (`data.py`)
2. BraTS maskesinde değeri 4 olan bir voksel üç bölgeden hangilerine girer?
3. `split_cases` neden kimlikleri karıştırmadan önce sıralar? En az kaç hasta ister?
4. Bir bölge hem tahminde hem gerçekte boşsa Dice kaçtır? Yalnızca birinde boşsa HD95 ne olur ve `evaluate.py` bu vakaları nasıl raporlar?
5. `predict_regions` hangi eşiği kullanır? TTA açıkken kaç olasılık haritasının ortalaması alınır?
6. `train` içinde `best_model.pt` hangi koşulda yazılır? `last_model.pt` ondan ne fazla saklar?
7. `remove_small_components` iki vokselin "aynı parça" olduğuna nasıl karar verir? Bu ayar neden varsayılan olarak kapalıdır?
8. Analiz sonucunda "orta hattı geçiyor" demek için tümörün yüzde kaçının küçük tarafta olması gerekir? Taraf neden dizi sırasına göre değil de affine'e göre bulunur?
9. Sunucu aynı anda neden iki analiz çalıştırmaz ve bunu hangi nesne sağlar? Analiz sürerken bir vakayı silmeye çalışırsan hangi HTTP kodunu alırsın?
10. `find_model` model dosyasını hangi sırayla arar? Karşılaştırmada önceki hacim 0 ise yüzde sütununda ne yazar?
11. Bir çekim RAS düzeninde kaydedilmişse model neden yine de doğru çalışır? Maske hangi düzende kaydedilir?
12. Test sonucundaki "%95 GA 0,64-0,79" ne demektir, ne demek değildir?
13. Kararsızlık haritasında 0 olan bir voksel kesin doğru mudur?
14. Başka bir web sitesi `127.0.0.1:8000` adresine silme isteği gönderirse ne olur?

---

## 9. Nereden başlamalı

Kodu değiştirerek öğrenmek okumaktan hızlıdır. Her değişiklikten sonra `pytest -q` çalıştır. Önerilen ilk adımlar, kolaydan zora:

1. **Hattı kendi gözünle çalıştır.** `python -m src.brats.synthetic --out data/fake --num-cases 12`, sonra `python -m src.brats.train --data-dir data/fake --out-dir runs/deneme --epochs 2 --roi 32 32 32 --init-filters 8 --num-workers 0`. `runs/deneme/history.json` ve `split.json` dosyalarını aç, içlerinde ne olduğuna bak.
2. **Bir eşiği değiştir, hangi testin kırıldığını gör.** `analysis.py` içindeki `MIDLINE_FRACTION`'ı 0,05'ten 0,6'ya çıkar ve `pytest tests/test_brats_analysis.py` çalıştır. Üç orta hat testi kırılır. Neden? (İpucu: ikisindeki kutu orta hattın iki yanına tam yarı yarıya düşer.) 0,5 yapınca neden yalnızca biri kırılır? Sonra eski hâline getir.
3. **Özet cümleye bir bilgi ekle.** `summary_sentence` içinde ödem hacmini (WT − TC) de yaz. `tests/test_brats_analysis.py` içindeki `test_summary_sentence_states_the_measurements_in_turkish` testine yeni bir `assert` ekle.
4. **Yeni bir girdi uyarısı ekle.** `quality.py` içinde, örneğin negatif yoğunluk değeri içeren sekans için bir uyarı yaz (`sequence_facts`'e bir alan, `quality_warnings`'e bir kontrol). `tests/test_followup.py` içindeki `_variant` yardımcısını kullanarak bir test ekle.
5. **Yeni bir klavye kısayolu ekle.** `app.js` içindeki `onKey`'e, örneğin opaklığı değiştiren bir tuş ekle ve `index.html`'deki kısayol tablosuna bir satır yaz. Tarayıcıda dene. Önce `viewer.js` içindeki `viewerKey`'e bak: seçtiğin tuş dolu olabilir.
6. **Daha büyük bir adım: eğitimde HD95'i izle.** `train.py` içindeki `_validate` şu an yalnızca Dice ölçüyor. `hd95_per_region`'ı da ekleyip `history.json`'a yazmayı dene. Dikkat: HD95 yavaştır ve boş maske kuralları (NaN) ortalamayı bozabilir; `evaluate.py` içindeki `_hd95_stats` nasıl çözdüğünü gösterir.

---

### Cevaplar

1. `MODALITIES = ("flair", "t1", "t1ce", "t2")`. Ağırlıklar "kanal 0 FLAIR'dir" diye öğrenir; sıra değişirse model yanlış sekansa yanlış anlam yükler.
2. Üçüne de: ET = 4 (ya da 3), TC = 1 + ET, WT = TC + 2 (`brats_labels_to_regions`).
3. Diskteki dosya sırası ayrımı etkilemesin, aynı seed her zaman aynı ayrımı versin diye. En az 3 hasta; azsa `ValueError` (`split_cases`).
4. Dice 1,0 (`dice_per_region`). HD95 NaN (tanımsız) olur (`hd95_per_region`); `_hd95_stats` bunları ortalamaya katmaz, `num_undefined` olarak sayar. Hiç tanımlı değer yoksa ortalama `null` yazılır.
5. 0,5 (`predict_regions`). TTA ile 4: orijinal + üç eksende ayna (`1 + len(_SPATIAL_AXES)`).
6. Epoch'un ortalama val Dice'ı şimdiye kadarki en iyiden büyükse (`val_mean > best_dice`). `last_model.pt` ayrıca optimizer ve scaler durumunu ve `history`'yi saklar, `--resume` için.
7. 26-komşuluk (`_CONNECTIVITY`, `connectivity=3`): yüz, kenar ya da köşeyle değmek yeter. Kapalıdır, çünkü gerçek ama küçük bir lezyonu da silebilir; yalnızca doğrulama hastalarında yararı görüldükten sonra açılmalıdır.
8. En az %5'i (`MIDLINE_FRACTION = 0.05`). Aynı beyin farklı eksen yönleriyle kaydedilebilir; `to_lps` affine'e bakıp diziyi LPS'ye çevirir, böylece yüksek indeks hep hastanın soludur.
9. İki 3D çıkarım belleği tüketir; `CaseStore._analysis_lock` (bir `threading.Lock`). Silme denemesi 409 döner ("Analiz sürerken vaka silinemez").
10. `NEURASCAN_MODEL` ortam değişkeni → `best_model.pt` → `demo_model.pt`. Önceki hacim 0 ise yüzde yerine "yeni" (sonraki > 0) ya da "—" (ikisi de 0) yazar (`_volume_change`, `percent_text`).
11. `LoadLPSd` çekimi ağa vermeden LPS'ye çevirir (`to_lps`). Maske `from_lps` ile dosyanın kendi düzenine (RAS) döner ve onun affine'iyle kaydedilir.
12. Benzer 55 hastayla ölçülen **ortalamanın** oynayabileceği aralığı gösterir. Tek bir hastadaki Dice'ın aralığı ya da modelin o hastadaki güveni değildir.
13. Hayır. Dört görünümün aynı çizdiğini söyler; dördü de aynı hatayı yapmış olabilir.
14. Tarayıcı isteğe o sitenin adını yazar (Origin); `LocalOnlyMiddleware` 403 döndürür ve hiçbir şey silinmez.
