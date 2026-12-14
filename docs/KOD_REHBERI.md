# NeuraScan kod rehberi

Bu rehber, projenin **bütün kodunu** baştan sona okumak isteyen, Python'u bilen ama derin öğrenmeye ya da tıbbi görüntülemeye yeni başlayan biri için yazıldı. Her dosya için şunları bulacaksın: ne işe yaradığı, önemli fonksiyonları (ne girer, ne çıkar), bir iki "neden böyle?" tasarım kararı ve testlerinin nerede olduğu. Bir kavram (Dice, sliding window, affine...) ilk kez geçtiği yerde kısaca açıklanır.

> **Tıbbi cihaz değildir.** NeuraScan bir öğrenci araştırma projesidir. Teşhis ya da tedavi kararı için kullanılamaz. Repoda eğitilmiş gerçek model ağırlığı yoktur; bu rehberde hiçbir başarı sayısı verilmez, çünkü henüz ölçülmüş bir sayı yoktur.

Okurken kodu yanında açık tut. Rehberdeki her fonksiyon adı koddadır; `grep -n "def ad" -r src backend` ile bulabilirsin.

İçindekiler

0. [Büyük resim](#0-büyük-resim)
1. [Klasör haritası](#1-klasör-haritası)
2. [Model tarafı: `src/brats/`](#2-model-tarafı-srcbrats)
3. [Sunucu: `backend/`](#3-sunucu-backend)
4. [Arayüz: `frontend/`](#4-arayüz-frontend)
5. [Testler](#5-testler)
6. [Kaggle defteri](#6-kaggle-defteri)
7. [CI (GitHub Actions)](#7-ci-github-actions)
8. [Eski 2D deneme dosyaları](#8-eski-2d-deneme-dosyaları)
9. [Kendini sına](#9-kendini-sına)
10. [Nereden başlamalı](#10-nereden-başlamalı)

---

## 0. Büyük resim

Projenin iki ayrı yarısı var:

- **Eğitim yarısı** (Kaggle'da, ekran kartıyla): BraTS veri setinden bir 3D model eğitilir, hiç görmediği test hastalarında ölçülür. Çıktısı `best_model.pt` ve `test_summary.json` dosyalarıdır.
- **Kullanım yarısı** (kendi bilgisayarında): Bu model dosyası `models/` klasörüne konur. Yerel sunucu dört MR dosyasını alır, modeli çalıştırır, ölçer, ekranda gösterir ve PDF yazar.

### Dört NIfTI dosyasından PDF'e: adım adım

1. **Dosya seçimi (tarayıcı).** Kullanıcı dört dosyayı bırakır. `frontend/app.js` içindeki `assignFiles` her dosyanın hangi sekans olduğunu `sequenceFromName` ile dosya adından çıkarır (`_seg` dosyalarını atlar). `submitUpload` dört dosyayı ve isteğe bağlı hasta etiketi / tarihi `FormData` ile `POST /api/cases` adresine gönderir.
2. **Kabul ve doğrulama (sunucu).** `backend/app.py` içindeki `upload_case` önce `require_model` ile bir model dosyası olduğunu kontrol eder, sonra `create_and_start` → `CaseStore.create` çağrılır (`backend/cases.py`). `create` her dosyayı nibabel ile okur, 3 boyutlu olduğunu ve dördünün aynı boyutta olduğunu denetler. Bunlar *hata*dır: vaka oluşmaz, kullanıcı 400 yanıtı alır.
3. **Girdi uyarıları.** Aynı sırada `backend/quality.py` içindeki `sequence_facts` her sekansın voksel boyutunu, yönelimini, affine'ini ve boş/sabit olup olmadığını toplar; `quality_warnings` bunları *uyarı* listesine çevirir. Uyarılar analizi durdurmaz, `case.json` içine yazılır.
4. **Vaka klasörü.** Dosyalar önce gizli bir `.yukleme-...` klasörüne yazılır, her şey yolundaysa klasör tek hamlede `data/cases/<vaka no>/` adına taşınır. `case.json` durumu `queued` olur.
5. **Analiz işi.** `start_analysis` vakayı "meşgul" işaretler (`CaseStore.reserve`) ve arka planda bir thread açar: `CaseStore.analyze` → `_run_model`. Aynı anda yalnızca bir analiz çalışır (`_analysis_lock`).
6. **Model.** `_run_model` önce `find_model` ile hangi checkpoint'in kullanılacağını bulur, sonra `src/brats/predict.py` içindeki `predict_case` çağrılır:
   - `load_checkpoint` ağı yeniden kurar ve ağırlıkları yükler;
   - `eval_transforms` dört dosyayı okur, kanal kanal normalize eder → `(4, H, W, D)` tensör;
   - `predict_regions` ağı hacim üzerinde pencere pencere kaydırır (sliding window), sigmoid ile olasılığa çevirir, 0,5 eşiğiyle evet/hayır maskesi yapar (isteğe bağlı TTA ile);
   - `postprocess_regions` bölgeleri iç içe yapar (ET ⊂ TC ⊂ WT);
   - `regions_to_brats_labels` üç maskeyi tek etiket haritasına (0, 1, 2, 4) çevirir ve `seg.nii.gz` olarak **girdi taramasının affine'iyle** kaydedilir.
7. **Ölçüm.** `src/brats/analysis.py` içindeki `analyze_segmentation` maskeden hacimleri, en geniş aksiyel çapı, tarafı, orta hat geçişini ve "atlanacak nokta"yı (`key_mm`) hesaplar. `summary_sentence` bunlardan sabit şablonlu bir Türkçe cümle kurar. Bu adımda yapay zekâ yoktur; her sayı elle kontrol edilebilir.
8. **Kayıt.** Sonuçlar, o anki model bilgisiyle (`describe_model`) birlikte `case.json` içine yazılır, durum `done` olur. Hata olursa durum `failed` olur ve hata metni saklanır.
9. **Ekran.** Tarayıcı bu sırada `openCase` içinde saniyede bir `GET /api/cases/<id>` sorar. Durum `done` olunca `showCase` sağ paneli (`renderPanel`) doldurur ve `viewer.load` ile NiiVue görüntüleyicisine sekansı ve maskeyi yükler.
10. **Değerlendirme ve karşılaştırma.** Radyolog "Uygun / Kısmen / Hatalı" seçip not yazar (`saveReview` → `PUT /review`). İsterse aynı hastanın eski bir çekimiyle karşılaştırır (`runCompare` → `GET /api/compare` → `backend/compare.py` içindeki `compare_cases`).
11. **PDF.** "PDF rapor oluştur" → `GET /api/cases/<id>/report.pdf` → `backend/report.py` içindeki `build_report`. Rapor; uyarıları, özeti, ölçümleri, varsa karşılaştırmayı, `render_key_slice` ile çizilen en büyük kesit görüntüsünü, model bilgisini (test Dice ve varsa HD95), radyolog değerlendirmesini ve sorumluluk notunu içerir.

```mermaid
flowchart TD
    subgraph Tarayıcı["Tarayıcı (frontend/app.js)"]
        A[4 NIfTI dosyası<br/>assignFiles / submitUpload]
        P[Saniyede bir sor<br/>openCase]
        V[showCase<br/>renderPanel + NiiVue]
        R[Değerlendirme / Karşılaştır / PDF]
    end
    subgraph Sunucu["Sunucu (backend/)"]
        B[upload_case → CaseStore.create<br/>doğrulama + quality_warnings]
        C[start_analysis → thread<br/>CaseStore.analyze]
        D[(data/cases/&lt;id&gt;/<br/>case.json, seg.nii.gz)]
        E[build_report → PDF]
        F[compare_cases]
    end
    subgraph Model["Model (src/brats/)"]
        G[predict_case<br/>load_checkpoint → eval_transforms<br/>→ predict_regions → postprocess_regions]
        H[analyze_segmentation<br/>summary_sentence]
    end
    A -->|POST /api/cases| B --> C --> G -->|seg.nii.gz| H --> D
    P -->|GET /api/cases/id| D
    D --> V --> R
    R -->|GET /api/compare| F
    R -->|GET report.pdf| E
    K[[Kaggle: train → evaluate<br/>best_model.pt + test_summary.json]] -.->|models/ klasörü| G
```

---

## 1. Klasör haritası

```
mri-decision-support-ai/
├── src/brats/            Model tarafı: veri, ön işleme, ağ, eğitim, ölçüm, tahmin
│   ├── data.py           Hasta klasörlerini bulma, train/val/test ayrımı, etiket ↔ bölge
│   ├── transforms.py     Dosyadan tensöre: okuma, normalize, veri çoğaltma
│   ├── model.py          SegResNet, checkpoint, sliding-window tahmin, TTA
│   ├── train.py          Eğitim döngüsü (komut satırı: python -m src.brats.train)
│   ├── metrics.py        Dice, HD95, hacim
│   ├── evaluate.py       Test hastalarında ölçüm (python -m src.brats.evaluate)
│   ├── model_card.py     Sonuç dosyalarından Türkçe model kartı
│   ├── postprocess.py    İç içe yapma, küçük parçaları silme
│   ├── predict.py        Tek hastada tahmin (python -m src.brats.predict)
│   ├── analysis.py       Maskeden hacim, çap, taraf, orta hat, özet cümle
│   └── synthetic.py      Test ve demo için sahte BraTS verisi
├── backend/              FastAPI sunucusu (python -m backend)
│   ├── app.py            HTTP uçları
│   ├── cases.py          Vaka klasörleri, yükleme, analiz işi, silme
│   ├── quality.py        Yüklemede girdi uyarıları
│   ├── compare.py        İki çalışmanın ölçüm karşılaştırması
│   ├── model_info.py     Hangi model, arayüze ne söylenecek
│   ├── report.py         PDF rapor
│   ├── make_demo.py      Sahte veriyle demo model + örnek vaka
│   ├── __main__.py       Sunucuyu başlatan komut
│   └── assets/fonts/     PDF için DejaVu yazı tipleri (Türkçe karakterler)
├── frontend/             Düz HTML/CSS/JS, derleme adımı yok
│   ├── index.html        Dört ekran + iki diyalog
│   ├── app.js            Bütün davranış
│   ├── app.css           Görünüm
│   ├── vendor/niivue.js  NIfTI görüntüleyici (yerel kopya)
│   └── fonts/            Yerel yazı tipleri (dışarıya istek yok)
├── tests/                pytest testleri
├── notebooks/            Kaggle eğitim defteri
├── docs/                 Türkçe rehberler (bu dosya dahil)
├── .github/workflows/    CI: her push/PR'da testler
├── src/inference.py, src/image_utils.py, src/report_generator.py, test_poc.py
│                         Eski 2D deneme (uygulama kullanmaz, bkz. bölüm 8)
├── requirements.txt      Bağımlılıklar
└── pytest.ini            Testler yalnızca tests/ altında aranır
```

Çalışırken oluşan ama repoda olmayan klasörler: `models/` (model dosyaları), `data/cases/` (vakalar), `data/demo_case/` (örnek vaka), `runs/` (eğitim çıktıları).

---

## 2. Model tarafı: `src/brats/`

Önerilen okuma sırası: `data.py` → `transforms.py` → `model.py` → `train.py` → `metrics.py` / `evaluate.py` / `model_card.py` → `postprocess.py` → `predict.py` → `analysis.py`. `synthetic.py` küçük bir yan dosyadır, istediğin zaman bakabilirsin.

### 2.1 `data.py`: hastaları bulmak ve ayırmak

**Ne için?** Diskteki BraTS klasörlerini bulur, hastaları eğitim / doğrulama / test gruplarına ayırır ve maskedeki sayıları modelin öğrendiği üç bölgeye çevirir.

> **Kavram: NIfTI, voksel, voksel boyutu (spacing), affine.** MR çekimi 3 boyutlu bir sayı dizisidir; her hücresine **voksel** (3D piksel) denir. `.nii` / `.nii.gz` (NIfTI) dosyası bu diziyi ve bir başlığı saklar. Başlıktaki **voksel boyutu** bir vokselin milimetre cinsinden kenarlarıdır (BraTS'ta 1 × 1 × 1 mm). **Affine** 4×4'lük bir matristir: "dizideki (i, j, k) indeksi, tarayıcının koordinat sisteminde kaç milimetrede?" sorusunu cevaplar. Voksel boyutu da affine'in içindedir. **Yönelim (orientation)** ise dizinin eksenlerinin hastanın hangi yönüne doğru büyüdüğüdür; nibabel bunu `('L', 'P', 'S')` gibi üç harfle söyler: 0. eksen hastanın soluna (Left), 1. eksen arkasına (Posterior), 2. eksen yukarısına (Superior) doğru büyür.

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

BraTS maskesindeki sayılar: 0 arka plan, 1 nekrotik çekirdek, 2 ödem, 4 kontrast tutan tümör (yeni sürümlerde 3). Üç bölge bunların birleşimidir: **TC** = 1 + 4, **WT** = 1 + 2 + 4, **ET** = 4. Yani bölgeler iç içedir.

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
| `train_transforms(roi_size)` | eğitim zinciri: oku, kanalları öne al, normalize et, rastgele `roi_size` kesit al, üç eksende rastgele ayna, parlaklık oynat |
| `eval_transforms(with_label=True)` | doğrulama / test / tahmin zinciri: oku, normalize et; **rastgelelik yok** |

`d` ile biten adlar (`LoadImaged`, `NormalizeIntensityd`...) MONAI'nin "sözlük" sürümleridir: `{"image": ..., "label": ...}` gibi bir sözlüğün belirtilen anahtarlarına uygulanırlar, böylece görüntü ve maske aynı rastgele kesiti / aynayı alır.

**Neden böyle?**

- **Normalize:** MR yoğunluklarının (CT'nin aksine) sabit bir birimi yoktur; aynı doku iki cihazda farklı sayı verir. `NormalizeIntensityd(nonzero=True, channel_wise=True)` her sekansı kendi içinde ortalama 0, standart sapma 1 yapar ve bunu **yalnızca beyin vokselleriyle** hesaplar (siyah arka planı saymaz).
- **Rastgele 3D kesit:** Bütün hacim (240×240×155) eğitimde ekran kartı belleğine sığmaz; her adımda `roi_size` boyutunda (varsayılan 128³) bir parça kesilir.
- **Ayna ve parlaklık:** Beyin kabaca simetriktir, aynalanmış beyin de geçerli bir beyindir. Az veriyle ezberlemeyi azaltır.

**Testler:** Ayrı bir test dosyası yok; `tests/test_brats_pipeline.py` eğitim ve tahmin yaparken bu zincirleri uçtan uca kullanır.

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
| `evaluate(data_dir, checkpoint, split_file, out_dir, subset="test", num_workers, tta, min_component_voxels)` | `<subset>_per_case.csv` (hasta başına Dice ve HD95) ve `<subset>_summary.json` (bölge başına ortalama / medyan / std / min Dice, HD95 istatistikleri, kullanılan ayarlar) yazar; özeti döndürür |
| `_dice_stats(values)` | liste → `{mean, median, std, min}` |
| `_hd95_stats(values)` | liste → yalnızca sonlu değerlerden istatistik + `num_finite`, `num_undefined` |

**Neden böyle?**

- Özet dosyası ayarları da kaydeder (`tta`, `min_component_voxels`, `hd95_convention`). Bir sayıyı okuyan kişi onun hangi koşulda ölçüldüğünü bilir.
- Tanımlı HD95 değeri hiç yoksa ortalama `None` (JSON'da `null`) yazılır; JSON'da NaN yoktur ve uydurma bir sayı da yazılmaz.
- Voksel boyutu dönüşümlerden değil, dosyanın kendisinden (`nib.load(...).header.get_zooms()`) okunur, çünkü transform zinciri başlık bilgisini düşürür.

**Testler:** `tests/test_brats_evaluate.py` (istatistik fonksiyonları), `tests/test_brats_pipeline.py` (yalnızca test hastalarının ölçülmesi, ayarların kaydedilmesi).

### 2.8 `model_card.py`: model kartı

**Ne için?** `test_summary.json`, `history.json` ve (varsa) `split.json` dosyalarından Türkçe, tek sayfalık bir model kartı (`docs/MODEL_KARTI.md`) üretir: veri, ayrım, test sonuçları, kullanım amacı, sınırlar. Komut: `python -m src.brats.model_card --summary ... --history ... --out docs/MODEL_KARTI.md`.

- `build_model_card(summary, history, split, dataset)` → Markdown metni.
- `write_model_card(summary_path, history_path, out_path, split_path, dataset)` → dosya yolu.
- `ModelCardError`: dosya eksik ya da bozuksa fırlatılır; kart yazılmaz.

**Neden böyle?** Karttaki her sayı verilen dosyalardan kopyalanır. Özet `test` alt kümesine ait değilse (`_check_summary`) ya da eğitim geçmişi boşsa (`_check_history`) komut kartı yazmayı reddeder. HD95 olmayan eski bir özet için "HD95 yok" yazar, sayı uydurmaz. İlk eğitilen modelin kartı repoda `docs/MODEL_KARTI.md` olarak durur; kaynak dosyaları `results/segresnet_brats2020/` klasöründedir.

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

- `predict_case(checkpoint, image_paths, out_path, tta=False, min_component_voxels=0)` → `{"output": yol, "volumes_cm3": {...}}`. `image_paths` sırası `flair, t1, t1ce, t2` olmalı; 4 değilse `ValueError`.

**Neden böyle?** Maske, girdi taramasının **kendi affine'iyle** kaydedilir. Tahmin aynı voksel ızgarasında olduğu için ITK-SNAP, 3D Slicer ya da NiiVue onu MR'ın tam üstüne oturtur. Bunu `test_predict_writes_mask_on_the_same_grid_as_the_scan` sınar. Dosyanın başındaki uyarı da önemlidir: girdi BraTS gibi hazırlanmamışsa (hizasız, kafatası çıkarılmamış) sonuç güvenilir değildir.

Sunucu `predict_case`'i varsayılan ayarlarla çağırır: TTA ve küçük parça temizleme arayüzde kapalıdır.

**Testler:** `tests/test_brats_pipeline.py`.

### 2.11 `analysis.py`: maskeden ölçüme

**Ne için?** Etiket haritasını radyoloğun kullanabileceği sayılara ve bir cümleye çevirir. Yalnızca sayma ve uzaklık ölçmedir; yapay zekâ yoktur.

| Ad | Girdi → çıktı |
|---|---|
| `analyze_segmentation(labels, affine, brain_mask=None)` | `(H, W, D)` etiket + affine → `{has_tumor, volumes_cm3, diameters_mm, side, crosses_midline, key_voxel, key_mm}` |
| `summary_sentence(analysis)` | bu sözlük → sabit şablonlu Türkçe cümle |
| `_axis_toward(affine, letters)` | affine'den hangi dizi ekseninin istenen anatomik yöne (ör. `"SI"`) baktığını bulur |
| `_diameters(mask2d, spacing)` | 2D bölge → en uzun çap ve ona dik genişlik (mm) |
| `MIDLINE_FRACTION` | 0,05: küçük taraftaki pay bundan büyükse "orta hattı geçiyor" |

**Neden böyle?**

- **Taraf, dizinin sırasına göre değil, affine'e göre bulunur.** `_axis_toward` yönelim harflerine bakar; 'L' ise yüksek indeks hastanın soludur. Aynı beyin farklı yönelimde kaydedilse de taraf değişmez (`test_side_follows_patient_orientation_not_array_order`).
- **Orta hat** beyin maskesi verilirse (sunucu FLAIR > 0 verir) beynin sol-sağ sınırlarının ortasıdır, verilmezse dizinin ortası. Kaba bir yaklaşımdır; arayüz bu yüzden "yaklaşık" yazar.
- `_diameters` çok büyük sınırlarda noktaları seyreltir (1500 nokta üstü), çünkü bütün nokta çiftlerini karşılaştırmak karesel maliyetlidir.
- `summary_sentence` sabit şablondur; sayıları ondalık virgülle (`_tr`) yazar. "Güven %" gibi ölçülmemiş bir skor üretmez.

**Testler:** `tests/test_brats_analysis.py`.

---

## 3. Sunucu: `backend/`

Önerilen okuma sırası: `model_info.py` → `quality.py` → `cases.py` → `compare.py` → `report.py` → `app.py` → `__main__.py` → `make_demo.py`.

### 3.1 `model_info.py`: hangi model, ne söylenecek

| Ad | Girdi → çıktı |
|---|---|
| `find_model(models_dir)` | sıra: `NEURASCAN_MODEL` ortam değişkeni → `best_model.pt` → `demo_model.pt`; yoksa `None` |
| `describe_model(models_dir)` | `{available, is_demo, name, epoch, test_dice, test_hd95, test_cases}` |
| `_hd95_means(summary)` | özetten bölge başına ortalama HD95; yoksa `None` |

**Neden böyle?** "Ölçülmemiş başarı iddia etme" kuralı burada uygulanır. `test_dice` yalnızca modelin yanında bir `test_summary.json` varsa ve model demo değilse dolar. Eski özetlerde HD95 yoksa `test_hd95` `None` olur; bir bölgenin HD95'i hiçbir vakada tanımlı değilse o bölge `None` olur. Arayüz ve PDF bu durumda HD95 satırını göstermez ya da bölgeye "yok" yazar.

`describe_model` her analizin sonunda çağrılır ve sonucu `case.json` içine kopyalanır. Böylece eski bir vaka, hangi modelle analiz edildiğini sonradan model değişse de hatırlar.

**Testler:** `tests/test_model_info.py`, `tests/test_backend.py` (`test_demo_model_is_flagged_and_real_model_wins_over_it`, `test_model_info_reports_test_dice_when_the_evaluation_file_is_present`).

### 3.2 `quality.py`: girdi uyarıları

**Ne için?** Yüklemede, analizi durdurmayan ama sonucun güvenilirliğini etkileyen durumları bulur.

| Ad | Girdi → çıktı |
|---|---|
| `sequence_facts(image, data)` | bir sekans → `{shape, spacing, axcodes, affine, all_zero, near_constant}` |
| `quality_warnings(facts)` | `{sekans: facts}` → `[{"code", "level": "warn" \| "strong", "message"}]` |
| `BRATS_SHAPE`, `BRATS_AXCODES`, `SPACING_TOLERANCE_MM`, `AFFINE_TOLERANCE`, `NEAR_CONSTANT_CV` | eşikler |

Uyarı kodları: `affine_mismatch` (güçlü), `spacing`, `shape`, `orientation`, `empty` (güçlü), `constant` (güçlü).

**Neden böyle?**

- "Hata" ile "uyarı" bilerek ayrılmıştır. Okunamayan dosya, 3D olmayan hacim ve farklı boyutlar `cases.py` içinde **hata**dır (analiz yapılamaz). Buradakiler **uyarıdır**: analiz yapılır ama radyolog nedenini görür.
- `affine_mismatch` "güçlü"dür: boyutlar aynı olsa da sekanslar hizasızsa model dört sekansı voksel voksel üst üste koyduğu için sonuç büyük olasılıkla yanlıştır.
- `_group` aynı uyarıyı paylaşan sekansları tek satırda toplar ("FLAIR, T1, T1ce, T2: voksel boyutu ..."), dört kopya yerine.
- Model görüntüyü yeniden yönlendirmeden okur; bu yüzden LPS dışı yönelim bir uyarıdır.

**Testler:** `tests/test_followup.py` (`test_quality_warnings_for_spacing_orientation_and_empty_sequence`, `test_differing_affines_with_the_same_shape_is_a_strong_warning`, `test_near_constant_sequence_is_flagged`, `test_clean_brats_like_input_only_warns_about_the_small_test_grid`).

### 3.3 `cases.py`: vakalar

**Ne için?** Her vaka bir klasördür; veritabanı yoktur. Bu dosya klasörleri oluşturur, okur, günceller, siler ve analizi yürütür.

| Ad | Girdi → çıktı |
|---|---|
| `CaseStore(cases_dir, models_dir)` | vaka deposu |
| `CaseStore.create(name, uploads, patient, study_date)` | dört dosyanın baytları → yeni vaka sözlüğü (`queued`); hatada `CaseError` |
| `CaseStore.reserve(case_id)` / `analyze(case_id)` / `_run_model(case_id)` | analizi başlat / yürüt / model + ölçüm; `analyze` asla hata fırlatmaz, sonucu vakaya yazar |
| `CaseStore.get`, `list`, `case_dir` | okuma; `case_dir` kimliği doğrular |
| `CaseStore.set_meta(case_id, changes)` | hasta etiketi / çalışma tarihi değiştir |
| `CaseStore.set_review(case_id, verdict, note)` | radyolog değerlendirmesi |
| `CaseStore.delete(case_id)` | vakayı sil; analiz sürüyorsa `CaseBusy` |
| `clean_patient`, `clean_study_date` | serbest metni ve `YYYY-AA-GG` tarihini doğrular |

**Neden böyle?**

- **Yarım vaka olmaz.** `create` her şeyi gizli bir `.yukleme-` klasörüne yazar, doğrulama geçince klasörü tek hamlede (`rename`) asıl adına taşır. Hata olursa gizli klasör silinir. Silme de tersini yapar: önce `.silinen-` adına taşı, sonra sil.
- **Kimlik deseni** (`_ID_PATTERN`) yalnızca küçük harf, rakam ve tireye izin verir; `/` ya da `..` ile `cases_dir` dışına çıkılamaz. `delete` ayrıca sembolik bağlantıları izlemez.
- **İki kilit.** `_analysis_lock`: aynı anda tek 3D çıkarım (ikisi belleği tüketir). `_write_lock`: `_update` `case.json`'u kilit içinde yeniden okuyup yazar; analiz sürerken radyoloğun kaydettiği hasta etiketi kaybolmaz.
- **"Meşgul" bilgisi bellekte** (`_active`). Sunucu yeniden başlarsa `case.json`'daki eski "running" yazısı yanıltıcıdır; neyin gerçekten çalıştığını yalnızca bu küme bilir.
- **Eski dosyalarla uyum.** Sonradan eklenen alanlar (`patient`, `study_date`, `warnings`) eski `case.json` dosyalarında yoktur; `_read` bunları `_DEFAULTS` ile tamamlar.
- `nib.load` dosya türünü addan anladığı için yüklenen bayt önce `.nii.gz`, olmazsa `.nii` adıyla denenir. `np.asanyarray(image.dataobj)` bütün veriyi okur, böylece yarım inmiş dosya burada yakalanır.

**Testler:** `tests/test_backend.py` (yükleme, reddedilen girdiler, başarısız analiz), `tests/test_followup.py` (hasta/tarih, eski dosyalar, silme güvenliği, analiz sürerken silme).

### 3.4 `compare.py`: takip karşılaştırması

**Ne için?** Tamamlanmış iki vakanın ölçümlerini yan yana koyar.

| Ad | Girdi → çıktı |
|---|---|
| `compare_cases(earlier, later)` | iki vaka sözlüğü → `{earlier, later, days, volumes_cm3, diameters_mm, same_model, note, sentence}`; uygun değilse `CompareError` |
| `order_pair(current, other)` | `(önceki, sonraki)`: iki tarih de varsa tarihler karar verir, yoksa diğer vaka "önceki" sayılır |
| `compare_sentence(result)` | şablonlu Türkçe cümle |
| `signed`, `percent_text` | "+1,2" / "−1,2", "−%20" / "yeni" / "—" |

**Neden böyle?**

- İki tarama birbirine **hizalanmaz** (registrasyon yok). Bu yüzden yalnızca her taramada ayrı ölçülmüş sayılar karşılaştırılır; değişimin *yeri* ya da RANO gibi bir yanıt kategorisi çıkarılmaz. Bu not (`NOT_REGISTERED_NOTE`) her sonuçla birlikte gönderilir.
- Önceki hacim 0 ise yüzde tanımsızdır: `percent` `None`, `note` "yeni" (bölge ortaya çıktı) ya da "yok" (iki çekimde de 0). Sıfıra bölme yerine dürüst bir etiket.
- Aynı sıralama kuralı JavaScript'te de vardır (`orderPair` in `app.js`); ekran ile PDF hep aynı "önceki / sonraki" sırasını gösterir.
- İki vaka farklı model dosyalarıyla analiz edildiyse `same_model` `False` olur; ekran ve PDF farkın bir kısmının modelden gelebileceğini yazar.

**Testler:** `tests/test_followup.py` (yüzde ve mutlak değişim, sıfır taban, eksik tarih, ters tarih sırası, uç nokta ve PDF).

### 3.5 `report.py`: PDF

| Ad | Girdi → çıktı |
|---|---|
| `build_report(case, case_dir, comparison=None)` | vaka sözlüğü + klasör (+ karşılaştırma) → PDF baytları |
| `render_key_slice(case_dir, with_overlay=True)` | FLAIR'in en büyük tümör kesiti → PIL görüntüsü (maskeli ya da maskesiz) |
| `hd95_line(hd95)` | `test_hd95` → "Ortalama HD95 (mm): WT 4,3 · TC 6,5 · ET yok" ya da `None` |
| `_comparison_section(...)` | karşılaştırma tablosu |
| `DISCLAIMER` | her raporun sonundaki sorumluluk notu |

**Neden böyle?**

- `render_key_slice` iki hacmi de `nib.as_closest_canonical` ile **RAS** yönelimine çevirir. Böylece çizim kodu dosyanın nasıl kaydedildiğinden bağımsızdır. Sonra görüntüyü **radyolojik gösterime** getirir: hastanın sağı görüntünün solunda (hastaya ayak ucundan bakıyormuş gibi). NiiVue de `isRadiologicalConvention: true` ile aynısını yapar.
- Yazı tipi olarak repodaki DejaVu kullanılır: "ş, ğ, ı, ³, ×" gibi karakterler standart PDF yazı tiplerinde yoktur.
- Demo model kullanıldıysa en üstte kırmızı bir uyarı kutusu çıkar. Test Dice yoksa "Bu modelin test başarısı ölçülmemiştir." yazar. HD95 satırı yalnızca özet dosyasında HD95 varsa eklenir.

**Testler:** `tests/test_backend.py` (`test_report_is_a_pdf`, `test_case_keeps_test_hd95_and_its_report_still_builds`), `tests/test_followup.py` (karşılaştırmalı rapor, uyarılı rapor), `tests/test_model_info.py` (`hd95_line`). PDF içindeki metin sıkıştırılmış ve gömülü yazı tipiyle kodlanmış olduğu için testte kolayca aranamaz; bu yüzden metni üreten küçük fonksiyonlar (`hd95_line` gibi) ayrıca test edilir.

### 3.6 `app.py`: HTTP uçları

**Ne için?** FastAPI uygulamasını kurar. Bütün uçlar `create_app` içinde tanımlanır.

| Uç | Fonksiyon | Ne yapar |
|---|---|---|
| `GET /api/model` | `model` | `describe_model` + örnek vaka var mı |
| `GET /api/cases` | `list_cases` | vaka listesi (yeniden eskiye) |
| `POST /api/cases` | `upload_case` | dört dosya + ad/hasta/tarih → vaka, analiz başlar (201) |
| `POST /api/cases/demo` | `demo_case` | örnek vakayı yükler |
| `GET /api/cases/{id}` | `get_case` | `case.json` |
| `PATCH /api/cases/{id}` | `update_meta` | hasta etiketi / tarih |
| `DELETE /api/cases/{id}` | `delete_case` | sil (204), analiz sürüyorsa 409 |
| `GET /api/compare?a=&b=` | `compare_endpoint` | a = önceki, b = sonraki |
| `GET /api/cases/{id}/volumes/{dosya}` | `volume` | `flair/t1/t1ce/t2/seg.nii.gz` (başka ad 404) |
| `PUT /api/cases/{id}/review` | `review` | değerlendirme |
| `GET /api/cases/{id}/report.pdf?compare=` | `report` | PDF (yalnızca `done` vakalar) |
| `/` | `StaticFiles` | `frontend/` klasörü |

**Neden böyle?**

- `create_app(..., background=True)`: testler `background=False` verir, analiz aynı thread'de biter ve test sonucu hemen okuyabilir. Klasör yolları da parametredir; testler geçici klasör kullanır, gerçek verine dokunmaz.
- `Review` ve `CaseMeta` Pydantic modelleridir. `verdict` yalnızca `"ok" | "partial" | "wrong"` olabilir; `CaseMeta` `extra="forbid"` ile bilinmeyen alanı 422 ile reddeder. `model_dump(exclude_unset=True)` sayesinde yalnızca gönderilen alan değişir.
- Frontend **en son** bağlanır (`app.mount("/")`); `/api/*` yolları önce eşleşir.
- `docs_url=None`: otomatik API sayfası kapalıdır; sunucu dışarıdan hiçbir şey yüklemez.

**Testler:** `tests/test_backend.py`, `tests/test_followup.py`.

### 3.7 `__main__.py`: başlatma

`python -m backend [--port 8000] [--no-browser]`. Sunucuyu **yalnızca `127.0.0.1`** adresinde başlatır (ağdaki başka bilgisayarlar erişemez) ve 1,2 saniye sonra tarayıcıyı açar. Testi yoktur.

### 3.8 `make_demo.py`: demo model

`python -m backend.make_demo`. `make_synthetic_dataset` ile 16 sahte hasta üretir, `train` ile küçük bir model eğitir (`init_filters=8`, 48³ parça), `models/demo_model.pt` olarak kopyalar ve modelin görmediği ayrı bir sahte hastayı `data/demo_case/` altına koyar. Bu model **hasta verisiyle eğitilmemiştir**; arayüz ve PDF bunu kırmızı uyarıyla belirtir. Testi yoktur (birkaç dakika sürer); aynı fonksiyonlar `conftest.py` içinde daha küçük ayarlarla sınanır.

---

## 4. Arayüz: `frontend/`

Derleme adımı yoktur: tarayıcı `index.html`'i açar, o da `app.css` ve `app.js`'i yükler. `app.js` bir ES modülüdür ve NiiVue'yu yerel `vendor/niivue.js` dosyasından içe aktarır.

### 4.1 `index.html`

Dört ekran (`<section>`) vardır; aynı anda yalnızca biri görünür:

| id | Ekran |
|---|---|
| `view-upload` | Yeni vaka formu (bırakma alanı, dört dosya yuvası, ad, hasta etiketi, tarih) |
| `view-progress` | "Model çalışıyor" ve geçen süre |
| `view-failed` | Analiz hatası |
| `view-case` | Görüntüleyici (`<canvas id="gl">`) + sağ panel |

Sağ paneldeki bölümler: demo uyarısı, girdi uyarıları (`warnings`), bulgu özeti, ölçümler ve bileşim çubuğu, karşılaştırma, katmanlar ve opaklık, model, radyolog değerlendirmesi, çalışma bilgisi, PDF ve silme. Ayrıca iki `<dialog>` vardır: silme onayı (`delete-dialog`) ve klavye kısayolları (`shortcut-help`).

**Neden böyle?** Ekranlar `hidden` özniteliğiyle gizlenir, sayfa hiç yeniden yüklenmez. Bütün metinler Türkçedir; ekran okuyucular için `aria-label`, `role="status"` ve `sr-only` etiketler kullanılır.

### 4.2 `app.js`: ana parçalar

Dosyanın başındaki yorum düzeni anlatır: `api`, ekranlar, görüntüleyici, panel, karşılaştırma, kısayollar. Bütün durum tek bir `state` nesnesindedir.

| Parça | Fonksiyonlar | Ne yapar |
|---|---|---|
| Sunucu | `api` | `fetch` sarmalayıcısı; sunucunun Türkçe `detail` mesajını `Error` olarak fırlatır |
| Ekranlar | `show`, `stopPolling` | dört ekrandan birini göster |
| Model durumu | `refreshModel`, `modelLine`, `hd95Parts` | sağ üstteki etiket ve paneldeki model satırı; test Dice ve varsa HD95 (mm) |
| Vaka listesi | `refreshCaseList`, `caseLabel` | üstteki açılır liste: "hasta · tarih · ad" |
| Yükleme | `renderSlots`, `sequenceFromName`, `assignFiles`, `openUpload`, `submitUpload`, `startCase` | dosyaları sekanslara eşle, gönder |
| Vaka açma | `openCase`, `showCase` | vakayı getir; bitmemişse saniyede bir sor; bitince paneli ve görüntüleyiciyi doldur |
| Panel | `renderPanel`, `renderWarnings`, `renderMeta`, `saveMeta` | ölçümler, bileşim çubuğu, uyarılar, hasta/tarih |
| Karşılaştırma | `orderPair`, `compareCandidates`, `fillCompareOptions`, `runCompare`, `renderCompare`, `percentText`, `closeCompare` | aday vakaları listele (aynı hasta önce), karşılaştır, tabloyu çiz |
| Silme | `askDelete`, `confirmDelete` | onay penceresi |
| Değerlendirme | `saveReview`, `reviewIsDirty`, `syncControls` | kaydet; PDF'ten önce kaydedilmemiş değişiklik varsa kaydet |
| Görüntüleyici | `viewer.init`, `viewer.load`, `viewer.applyLayers`, `viewer.setView`, `viewer.jump`, `viewer.readout` | NiiVue'yu kur, sekans + maske yükle, katman renkleri, görünüm, en büyük kesite atla, alt bilgi satırı |
| Eylemler | `setSequence`, `setView`, `toggleMask`, `jumpToLargest` | düğmelerle kısayolların ortak kullandığı işlemler |
| Kısayollar | `onKey`, `isTyping`, `toggleHelp`, `stop` | 1-4 sekans, A/C/S görünüm, M maske, G atla, ? yardım |
| Başlangıç | `route`, `wire`, `start` | adres çubuğu (`#/vaka/<id>`), olay dinleyicileri |

**Neden böyle?**

- **Adres çubuğu durumu tutar.** Açık vaka `#/vaka/<id>` olarak yazılır; sayfayı yenileyince aynı vakaya dönülür. `startCase` yeni vakayı açmak için yalnızca `location.hash`'i değiştirir, `hashchange` olayı `route` → `openCase`'i çağırır.
- **Yarış koşullarına karşı korumalar.** `openCase` ve `runCompare`, cevap gelene kadar kullanıcı başka vakaya geçtiyse sonucu atar (`state.caseId !== caseId`). `viewer.load` her yüklemeye bir numara verir (`state.loadToken`); yavaş kalan eski yükleme yenisinin üstüne yazamaz.
- **Kısayollar capture aşamasında dinlenir** (`addEventListener("keydown", onKey, true)`). NiiVue'nun tuval üzerindeki kendi tuşları (ör. M) bizimkilerle çakışırdı; işlenen tuş `stop` ile durdurulur. Metin kutusuna yazarken kısayollar çalışmaz (`isTyping`).
- **Tarih elle bölünür** (`dateTr`): `new Date("2026-02-21")` UTC gece yarısıdır ve bazı saat dilimlerinde bir önceki günü gösterebilir.
- **Rapor sekmesi tıklama anında açılır** (`window.open("", "_blank")`), sonra PDF adresine yönlendirilir; aksi hâlde açılır pencere engelleyicisi sekmeyi durdurur.
- **Maske renkleri** `viewer.applyLayers` içinde bir etiket tablosuyla verilir; gizli katmanın saydamlığı 0 olur. Aynı renkler `backend/report.py` içindeki `LABEL_COLORS` ile aynıdır.

### 4.3 `app.css`

Koyu, düşük parlamalı bir okuma odası teması. Renkler `:root` içindeki CSS değişkenlerindedir (`--bg`, `--text`, `--warn`, `--edema`, `--core`, `--enhancing`...). Ekranda güçlü renk olarak yalnızca üç tümör katmanı ve uyarılar kullanılır, göz veriye gitsin diye. Yazı tipleri `@font-face` ile `fonts/` klasöründen yüklenir (dışarıya istek yok). `@media (max-width: 980px)` dar pencerede paneli görüntüleyicinin altına alır.

**Testler:** Arayüzün tarayıcı testi yoktur. `tests/test_backend.py` içindeki `test_frontend_is_served_at_the_root` ve `test_frontend_shows_hd95_next_to_test_dice`, `tests/test_followup.py` içindeki `test_frontend_has_compare_delete_and_shortcut_help` yalnızca dosyaların sunulduğunu ve belirli öğelerin bulunduğunu denetler. JavaScript sözdizimini yerelde `node --check frontend/app.js` ile kontrol edebilirsin (CI bunu yapmaz).

---

## 5. Testler

`pytest -q` ile çalışır; `pytest.ini` yalnızca `tests/` klasörüne bakar. Testlerin çoğu CPU'da saniyeler içinde biter, çünkü `tests/conftest.py` iki ortak fikstür (fixture) sağlar:

- `fake_brats_dir`: `make_synthetic_dataset` ile 8 sahte hasta, 32³ boyutunda.
- `tiny_checkpoint`: bu veriyle 1 epoch eğitilmiş küçük bir model (`init_filters=8`). Neredeyse hiç öğrenmemiştir ama bütün hattı çalıştırmaya yeter.

İkisi de `scope="session"`dır: bütün test oturumunda bir kez üretilir.

| Test dosyası | Sınadığı kod |
|---|---|
| `test_brats_data.py` | `src/brats/data.py` |
| `test_brats_model.py` | `src/brats/model.py` |
| `test_brats_pipeline.py` | `train.py`, `evaluate.py`, `predict.py` (ve dolaylı olarak `transforms.py`) |
| `test_brats_metrics.py` | `metrics.py` |
| `test_brats_evaluate.py` | `evaluate.py` istatistikleri |
| `test_brats_model_card.py` | `model_card.py` |
| `test_brats_postprocess.py` | `postprocess.py` |
| `test_brats_analysis.py` | `analysis.py` |
| `test_model_info.py` | `backend/model_info.py`, `backend/report.py` içindeki `hd95_line` |
| `test_backend.py` | sunucu: yükleme, analiz, değerlendirme, rapor, güvenlik |
| `test_followup.py` | karşılaştırma, hasta/tarih, girdi uyarıları, silme, arayüz öğeleri |
| `test_image_utils.py`, `test_report.py` | eski 2D deneme dosyaları (bölüm 8) |

Testlerin adları birer cümledir (`test_training_never_touches_test_patients`). Bir testi okumak, kodun hangi davranışı *söz verdiğini* öğrenmenin en hızlı yoludur.

Bağımlılık yoksa testler hata vermez, atlanır: dosyaların başındaki `pytest.importorskip("monai")` gibi satırlar bunu sağlar.

---

## 6. Kaggle defteri

`notebooks/kaggle_egitim.ipynb`, eğitimi Kaggle'ın ücretsiz ekran kartında baştan sona yürütür. Hücreler sırayla: ekran kartı kontrolü → repoyu `main` dalından klonla, MONAI ve nibabel'i kur → `/kaggle/input` altında BraTS klasörünü bul (`DATA_DIR`) → önceki oturumun çıktısı varsa `last_model.pt` vb. kopyala → 40 hasta, 2 epoch'luk kısa deneme → asıl eğitim (`--epochs 100 --resume --max-hours 8`) → kayıp ve val Dice grafikleri → test ölçümü (`RUN_TEST = True` yapılmadan çalışmaz) → model kartı ve teslim dosyalarını tek bir zip'te toplama.

**Neden böyle?** Defter kod içermez, yalnızca `python -m src.brats.train` gibi komutları çağırır; eğitim mantığının tek kaynağı `src/brats/` kalır. Test hücresinin bir bayrakla kilitli olması, test hastalarına yanlışlıkla erken bakılmasını önler. Adım adım anlatım: [`KAGGLE_REHBERI.md`](KAGGLE_REHBERI.md).

---

## 7. CI (GitHub Actions)

`.github/workflows/ci.yml`: `main` dalına her push'ta ve her pull request'te Ubuntu üzerinde Python 3.11 kurar, PyTorch'un **yalnızca CPU** sürümünü ve diğer bağımlılıkları yükler, `pytest -v` çalıştırır. CPU sürümü indirmeyi küçük tutar; testler zaten sahte veriyle CPU'da çalışacak şekilde yazılmıştır. README'deki "CI" rozeti bu işin sonucunu gösterir.

---

## 8. Eski 2D deneme dosyaları

`src/inference.py`, `src/image_utils.py`, `src/report_generator.py` ve kökteki `test_poc.py` projenin ilk aşamasından kalmadır: tek bir 2D kesiti hazır eğitilmiş bir U-Net'e (torch.hub'dan indirilen) verip ısı haritası çıkaran bir denemeydi (`PHASE1_PLAN.md`). **Uygulama bu dosyaları kullanmaz.** `report_generator.py` içindeki "güven" ve "şiddet" skorları ölçülmüş bir şeye dayanmadığı için yeni arayüzde yoktur. Testleri (`tests/test_image_utils.py`, `tests/test_report.py`) hâlâ çalışır; dosyalar tarihçe olarak durmaktadır.

---

## 9. Kendini sına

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

---

## 10. Nereden başlamalı

Kodu değiştirerek öğrenmek okumaktan hızlıdır. Her değişiklikten sonra `pytest -q` çalıştır. Önerilen ilk adımlar, kolaydan zora:

1. **Hattı kendi gözünle çalıştır.** `python -m src.brats.synthetic --out data/fake --num-cases 12`, sonra `python -m src.brats.train --data-dir data/fake --out-dir runs/deneme --epochs 2 --roi 32 32 32 --init-filters 8 --num-workers 0`. `runs/deneme/history.json` ve `split.json` dosyalarını aç, içlerinde ne olduğuna bak.
2. **Bir eşiği değiştir, hangi testin kırıldığını gör.** `analysis.py` içindeki `MIDLINE_FRACTION`'ı 0,05'ten 0,6'ya çıkar ve `pytest tests/test_brats_analysis.py` çalıştır. İki orta hat testi kırılır. Neden? (İpucu: o testlerdeki kutu orta hattın iki yanına tam yarı yarıya düşer.) 0,5 yapınca neden hiçbir test kırılmaz? Sonra eski hâline getir.
3. **Özet cümleye bir bilgi ekle.** `summary_sentence` içinde ödem hacmini (WT − TC) de yaz. `test_summary_sentence_states_the_measurements_in_turkish` testine yeni bir `assert` ekle.
4. **Yeni bir girdi uyarısı ekle.** `quality.py` içinde, örneğin negatif yoğunluk değeri içeren sekans için bir uyarı yaz (`sequence_facts`'e bir alan, `quality_warnings`'e bir kontrol). `tests/test_followup.py` içindeki `_variant` yardımcısını kullanarak bir test ekle.
5. **Yeni bir klavye kısayolu ekle.** `app.js` içindeki `onKey`'e, örneğin opaklığı değiştiren bir tuş ekle ve `index.html`'deki kısayol tablosuna bir satır yaz. `node --check frontend/app.js` ile sözdizimini kontrol et, tarayıcıda dene.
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
8. %5 (`MIDLINE_FRACTION = 0.05`). Aynı beyin farklı eksen yönleriyle kaydedilebilir; affine'deki yönelim harfleri (`_axis_toward`) hangi indeksin hastanın soluna baktığını söyler.
9. İki 3D çıkarım belleği tüketir; `CaseStore._analysis_lock` (bir `threading.Lock`). Silme denemesi 409 döner ("Analiz sürerken vaka silinemez").
10. `NEURASCAN_MODEL` ortam değişkeni → `best_model.pt` → `demo_model.pt`. Önceki hacim 0 ise yüzde yerine "yeni" (sonraki > 0) ya da "—" (ikisi de 0) yazar (`_volume_change`, `percent_text`).
