# Kendi modelimizi eğitmek: 3D SegResNet + BraTS

Bu belge `src/brats/` klasöründeki eğitim hattını baştan sona anlatır: ne yapıyor, neden öyle yapıyor, nasıl çalıştırılır ve sonuç nasıl okunur.

> Bu sistem tıbbi cihaz değildir. Buradaki model yalnızca araştırma ve eğitim amaçlıdır; çıktıları teşhis için kullanılamaz.

## 1. Büyük resim

Hat şunu yapar:

```
BraTS hastaları (her biri 4 MR hacmi + uzman maskesi)
        │
        ├─ hastaları ayır:  train (%70)  /  val (%15)  /  test (%15)
        │
   train ─▶ rastgele 3D parça kes ─▶ SegResNet ─▶ Dice kaybı ─▶ ağırlıkları güncelle
   val   ─▶ tüm hacmi tara ─▶ Dice ölç ─▶ en iyiyse best_model.pt olarak kaydet
        │
   test  ─▶ (eğitim bittikten sonra, tek sefer) tüm hacmi tara ─▶ dürüst Dice raporu
```

Sonuçta elimizde iki şey olur: kendi eğittiğimiz ağırlıklar (`best_model.pt`) ve modelin hiç görmediği hastalardaki başarısını gösteren bir rapor. İlk model Aralık 2026'da eğitildi; sonuçları [`MODEL_KARTI.md`](MODEL_KARTI.md) dosyasındadır.

## 2. Veri: BraTS nedir?

BraTS, beyin tümörü (glioma) hastalarının MR görüntülerinden oluşan açık bir yarışma veri setidir. BraTS2020 eğitim setinde 369 hasta vardır. Her hasta bir klasördür:

| Dosya | Ne gösterir |
|---|---|
| `*_flair.nii` | FLAIR: ödem (tümör çevresindeki şişlik) parlak görünür |
| `*_t1.nii` | T1: genel anatomi |
| `*_t1ce.nii` | Kontrastlı T1: aktif (kontrast tutan) tümör parlak görünür |
| `*_t2.nii` | T2: sıvı parlak görünür |
| `*_seg.nii` | Uzman radyologların elle çizdiği maske ("doğru cevap") |

Dört MR aynı hastanın aynı anına aittir ve BraTS bunları önceden hazırlamıştır: birbirine hizalanmış, kafatası çıkarılmış, 1 mm'lik voksellere getirilmiş (240 × 240 × 155). Bu sayede dördünü üst üste koyup modele **4 kanallı tek bir 3D görüntü** olarak verebiliyoruz. Bir fotoğrafın kırmızı-yeşil-mavi kanalları gibi düşün; burada kanallar FLAIR, T1, T1ce, T2.

`.nii` (NIfTI) bir 3D hacim dosyası biçimidir. İçinde voksel değerleri ve "affine" denen, hacmin gerçek dünyadaki konumunu ve voksel boyutunu söyleyen bir matris bulunur. Python'da `nibabel` ile okunur.

### Maskedeki sayılar ve üç bölge

Maskede her vokselin bir etiketi vardır:

| Etiket | Anlamı |
|---|---|
| 0 | Sağlıklı doku / arka plan |
| 1 | Nekrotik çekirdek (ölü tümör dokusu) |
| 2 | Ödem ve kontrast tutmayan tümör (BraTS 2021 tanımı; BraTS 2020 ikincisini 1 numaraya koyardı) |
| 4 | Kontrast tutan (aktif) tümör |

BraTS modelleri bu etiketleri doğrudan değil, iç içe geçmiş üç bölge olarak öğrenir ve bu üç bölge üzerinden puanlanır:

| Bölge | İçeriği | Klinik anlamı |
|---|---|---|
| **WT** (whole tumor) | 1 + 2 + 4 | Tümörün tüm yayılımı |
| **TC** (tumor core) | 1 + 4 | Tümörün çekirdeği, cerrahinin hedefi |
| **ET** (enhancing tumor) | 4 | Aktif kısım |

Yani modelin çıktısı 3 kanaldır ve her kanal bir evet/hayır sorusudur: "bu voksel TC'de mi?", "WT'de mi?", "ET'de mi?". Bu dönüşümü `data.py` içindeki `brats_labels_to_regions` yapar; tersini `regions_to_brats_labels`.

## 3. Hastaları ayırmak: train / val / test

`split_cases` hastaları sabit bir tohumla (seed=42) üçe böler ve sonucu `split.json` dosyasına yazar.

- **train:** Model bunlardan öğrenir.
- **val:** Eğitim sırasında her epoch sonunda ölçülür; "en iyi model hangisi" kararı buna göre verilir.
- **test:** Eğitim boyunca hiç açılmaz. En sonda bir kez ölçülür.

İki kural çok önemli:

1. **Ayrım hasta bazındadır, kesit bazında değil.** Aynı hastanın kesitleri hem eğitimde hem testte olursa model o beyni zaten görmüş olur ve puan olduğundan iyi çıkar. Buna veri sızıntısı (data leakage) denir.
2. **Test puanına bakıp modeli değiştirirsen o puan artık dürüst değildir.** Ayar yaparken hep val puanına bak. Test en sona kalır.

`split.json` bir kez oluşturulunca eğitim onu yeniden kullanır; böylece eğitime devam etsen de test hastaları değişmez.

## 4. Ön işleme ve veri çoğaltma (`transforms.py`)

**Yönelim.** BraTS dosyalarının eksen sırası LPS'dir ve model yalnızca bunu görmüştür. Ölçüm ve tahminde her çekim önce LPS'ye çevrilir (`orientation.py`), maske sonra dosyanın kendi düzenine döner. Voksel değerleri değişmez.

**Normalizasyon.** MR'da piksel değerlerinin sabit bir birimi yoktur; aynı doku bir cihazda 400, diğerinde 1200 çıkabilir. Bu yüzden her hacim, her kanal için ayrı ayrı, yalnızca beyin vokselleri kullanılarak ortalaması 0 ve standart sapması 1 olacak şekilde ölçeklenir.

**Rastgele parça.** 4 × 240 × 240 × 155'lik hacim tek seferde ekran kartına sığmaz. Eğitimde her hastadan rastgele 128 × 128 × 128'lik bir parça kesilir. Her epoch'ta farklı bir parça gelir.

**Veri çoğaltma (augmentation).** 369 hastanın 259'u eğitimdedir ve bu derin öğrenme için azdır; model ezberlemeye meyleder. Her epoch'ta görüntüyü biraz değiştirerek modele "yeni" örnekler gösteririz: rastgele aynalama (üç eksende) ve parlaklık/kontrastta küçük oynamalar.

Val ve test tarafında kesme ve rastgelelik yoktur; yalnızca yükleme ve normalizasyon.

## 5. Model: SegResNet (`model.py`)

SegResNet, BraTS 2018'i kazanan mimaridir. Bir kodlayıcı-çözücü (encoder-decoder) ağıdır:

- **Kodlayıcı** hacmi adım adım küçültür (128 → 64 → 32 → 16) ve her adımda özellik haritası sayısını iki katına çıkarır (16 → 32 → 64 → 128). Küçülen hacimde her voksel daha geniş bir alanı "görür"; model böylece bağlamı öğrenir ("burası beynin neresi, çevresinde ne var").
- **Çözücü** hacmi tekrar orijinal boyuta büyütür. Her seviyede kodlayıcının aynı çözünürlükteki çıktısı eklenir (skip connection); böylece küçültürken kaybolan ince sınır bilgisi geri gelir.
- Her blok **artık (residual)** bloktur: çıktı = girdi + öğrenilen değişiklik. Bu, derin 3D ağların eğitilebilmesini sağlar.

Girdi `(B, 4, H, W, D)`, çıktı `(B, 3, H, W, D)`. Çıktı ham puandır (logit); `sigmoid` ile 0-1 arası olasılığa çevrilir, 0.5'in üstü "bu bölgede" sayılır.

**Kayan pencere.** Tahminde tüm hacim gerekir ama model 128'lik parçalarla eğitildi. `predict_regions` modeli hacmin üzerinde yarı yarıya örtüşen pencerelerle gezdirir ve örtüşen yerlerin ortalamasını alır.

## 6. Eğitim döngüsü (`train.py`)

**Dice skoru.** İki maskenin ne kadar örtüştüğünü ölçer:

```
Dice = 2 × (kesişim) / (tahminin büyüklüğü + gerçeğin büyüklüğü)
```

1.0 tam örtüşme, 0.0 hiç örtüşmeme demektir.

**Neden Dice kaybı?** Bir beyin hacminde voksellerin kabaca %99'u sağlıklıdır. "Her yer sağlıklı" diyen bir model voksel bazında %99 doğru olur ama hiçbir işe yaramaz. Dice yalnızca tümör bölgesinin örtüşmesine baktığı için bu tuzağa düşmez. Kayıp = 1 − Dice; eğitim bunu küçültmeye çalışır.

**Bir epoch'ta olanlar:**

1. Her train hastasından bir parça alınır, model tahmin üretir, Dice kaybı hesaplanır.
2. Geri yayılım (backpropagation) her ağırlığın kayba katkısını hesaplar, Adam optimizer ağırlıkları kaybı azaltacak yönde biraz değiştirir.
3. Tüm val hastaları kayan pencereyle taranır, TC/WT/ET için Dice ölçülür.
4. Val ortalaması şimdiye kadarki en iyiyse `best_model.pt` yazılır. Her durumda `last_model.pt` (devam etmek için) ve `history.json` güncellenir.

**Öğrenme hızı** kosinüs eğrisiyle azalır: başta büyük adımlar, sonda ince ayar.

**Karışık hassasiyet (AMP).** CUDA'lı kartta hesaplar yer yer 16 bit yapılır; bellek kabaca yarıya iner, eğitim hızlanır.

## 7. Çalıştırma

### Önce kendi bilgisayarında, sahte veriyle (1 dakika)

Kodun çalıştığını gerçek veriye geçmeden doğrulamak için:

```bash
pip install -r requirements.txt
python -m src.brats.synthetic --out data/fake_brats --num-cases 14
python -m src.brats.train --data-dir data/fake_brats --out-dir runs/fake \
    --epochs 25 --roi 32 32 32 --init-filters 8 --batch-size 2 --lr 2e-3 --num-workers 0
python -m src.brats.evaluate --data-dir data/fake_brats \
    --checkpoint runs/fake/best_model.pt --split runs/fake/split.json --out-dir runs/fake/eval
```

Sahte veri tıbbi veri değildir; içinde küre şeklinde uydurma "tümörler" vardır. Buradaki puanların hiçbir anlamı yoktur, amaç yalnızca hattın uçtan uca çalıştığını görmektir.

### Kaggle'da gerçek eğitim

Hazır defter: `notebooks/kaggle_egitim.ipynb`. Hesap açmaktan dosyaları indirmeye kadar her adım [`KAGGLE_REHBERI.md`](KAGGLE_REHBERI.md) içinde anlatılıyor.

Defterin yaptığı işin özü bu komut ve aşağıdaki değerlendirme komutudur:

```bash
python -m src.brats.train --data-dir <BraTS eğitim klasörü> --out-dir /kaggle/working/segresnet \
    --epochs 100 --resume --max-hours 8
```

`--max-hours 8` eğitimi oturum sınırına çarpmadan düzgünce durdurur; `--resume` bir sonraki oturumda kaldığı epoch'tan sürdürür. `split.json` aynı kaldığı için test hastaları değişmez.

**Kendi kartın (RX 9060 XT) için not:** PyTorch'ta AMD kartlarla 3D eğitim pratikte Linux + ROCm ister. Windows'taki DirectML yolu 2D çıkarım için yeterliydi ama 3D eğitimde güvenilir değil. Bu yüzden eğitim için Kaggle öneriyorum.

### Test hastalarında değerlendirme

```bash
python -m src.brats.evaluate --data-dir <BraTS eğitim klasörü> \
    --checkpoint /kaggle/working/segresnet/best_model.pt \
    --split /kaggle/working/segresnet/split.json \
    --out-dir /kaggle/working/segresnet/eval
```

Çıktılar: `test_per_case.csv` (her hasta için TC/WT/ET Dice, HD95, tahmin edilen ve gerçek hacim) ve `test_summary.json` (ortalama, medyan, standart sapma, en kötü vaka, hacim hatası; ayrıca kullanılan ayarlar). HD95'in ne olduğu 8. bölümde.

### Tek hastada tahmin

```bash
python -m src.brats.predict --checkpoint best_model.pt \
    --flair h_flair.nii --t1 h_t1.nii --t1ce h_t1ce.nii --t2 h_t2.nii --out h_tahmin.nii.gz
```

Çıktı, girdiyle aynı ızgarada bir etiket haritasıdır (0/1/2/4) ve bölge hacimlerini cm³ olarak yazdırır. ITK-SNAP ya da 3D Slicer'da MR'ın üstüne bindirip bakabilirsin.

### İsteğe bağlı iki ayar: `--tta` ve `--min-component-voxels`

İkisi de hem `predict` hem `evaluate` komutunda vardır ve **varsayılan olarak kapalıdır**. Yazmazsan hiçbir şey değişmez.

**`--tta` (test-time augmentation, test anında çoğaltma).** Model taramayı bir kez normal, sonra üç eksende ayrı ayrı aynalanmış hâliyle üç kez daha görür. Her aynalı cevap geri çevrilip orijinalin üstüne oturtulur ve dört olasılık haritasının ortalaması alınır; 0.5'in üstü "bölgede" sayılır. Eğitimde model zaten aynalanmış beyinler gördüğü için her aynalı görüş adil bir "ikinci görüş"tür. Bedeli: 4 kat süre.

**`--min-component-voxels N` (küçük parça temizleme).** Model bazen tümörden uzakta birkaç voksellik tek tük noktalar işaretler. Bu ayar her bölgede (TC, WT, ET ayrı ayrı) birbirine değen vokselleri bir "parça" sayar ve N vokselden küçük parçaları siler. Köşeden değen vokseller de aynı parça sayılır. Temizlikten önce ve sonra bölgeler iç içe hâle getirilir (ET ⊂ TC ⊂ WT), bu yüzden sonuç her zaman tutarlıdır.

Dikkat: bu ayar gerçek ama çok küçük bir bölgeyi de silebilir (özellikle küçük ET). 1 mm vokselde 1 cm³ = 1000 voksel; örneğin N=100 yaklaşık 0,1 cm³'ten küçük parçaları siler (bu sayı yalnızca birim örneğidir, önerilen bir değer değildir).

Eğitilmiş modelde TTA'yı ve hacim hatasını ölçmek için hazır defter: `notebooks/kaggle_degerlendirme.ipynb`. Henüz çalıştırılmadı; TTA'nın bu modelde işe yarayıp yaramadığını bilmiyoruz.

**Bu iki ayarı nasıl seçmeli?** Test hastalarına bakarak değil. Önce doğrulama (val) hastalarında dene:

```bash
python -m src.brats.evaluate ... --subset val --out-dir runs/segresnet/eval_val_tta --tta
```

Val sonucu belirgin iyileşiyorsa kullan, sonra test ölçümünü **bir kez** aynı ayarla yap. Kullandığın ayarlar `test_summary.json` içinde (`tta`, `min_component_voxels`) kayıtlı kalır ve model kartında görünür. Arayüzde de aynı ayarı kullanmak istersen bunu ayrıca bağlamak gerekir; şu an arayüz ikisini de kapalı kullanır.

Küçük bir ayrıntı: varsayılan ayarlarla `evaluate` modelin ham çıktısını puanlar; `predict` ise kaydetmeden önce bölgeleri her zaman iç içe hâle getirir. `--min-component-voxels` verildiğinde `evaluate` de iç içe hâle getirip öyle puanlar.

### Model kartı

Test ölçümü bittikten sonra modelin tek sayfalık "kimlik kartını" üret:

```bash
python -m src.brats.model_card --summary runs/segresnet/eval/test_summary.json \
    --history runs/segresnet/history.json --out runs/segresnet/MODEL_KARTI.md --dataset "BraTS2020 eğitim seti"
```

Kartta veri ayrımı (train/val/test hasta sayıları; `split.json` `history.json` ile aynı klasördeyse kendiliğinden bulunur), epoch sayısı, test Dice ve HD95 değerleri, kullanım amacı ve sınırlar yer alır. Her sayı bu dosyalardan kopyalanır. Dosya eksikse ya da içinde gerekli değer yoksa komut kartı **yazmaz** ve nedenini söyler; hiçbir boşluğu tahminle doldurmaz. `--dataset` yazmazsan kartta "belirtilmedi" görünür. Kaggle defterinin son hücresi bu kartı kendisi üretir ve zip'e koyar.

## 8. Sonuçları okumak

- **Ortalamaya değil, dağılıma bak.** `test_per_case.csv` içindeki en kötü vakalar ortalamadan daha öğreticidir. Bir doktor için "ortalama 0.85" değil, "hangi tip vakada çuvallıyor" önemlidir.
- **HD95 (milimetre, düşük iyi).** Dice "ne kadar örtüşüyor" sorusunu, HD95 "sınırlar birbirinden ne kadar uzak" sorusunu cevaplar. Tahminin kenarındaki her nokta için uzman maskesinin kenarına en yakın uzaklık ölçülür (iki yönde de), bu uzaklıkların %95'lik değeri alınır. Maksimum yerine %95 kullanılması, tek bir başıboş vokselin sonucu domine etmesini engeller. Hesap vokselin gerçek boyutunu (mm) kullanır.
- **Boş maskelerde HD95 kuralı.** Kenar yoksa uzaklık da yoktur, o yüzden bir kural gerekir:
  - Bölge hem tahminde hem gerçekte yoksa (doğru şekilde "yok" dedi): HD95 = 0, Dice = 1.
  - Bölge yalnızca birinde varsa (model kaçırdı ya da uydurdu): HD95 **tanımsız**. CSV'de `nan` yazılır; ortalama, medyan vb. hesaba katılmaz ve özetteki `num_undefined` sayısında ayrıca sayılır. Bu vakaların Dice değeri zaten 0'dır, yani hata gizlenmez.
  - Bir bölgede hiç tanımlı değer yoksa özet o istatistiği `null` olarak yazar, sayı uydurmaz.
- **ET genelde en düşük çıkar.** Küçük bir bölgedir; birkaç voksellik hata Dice'ı çok oynatır. Bazı hastalarda ET hiç yoktur; model orada bir şey uydurursa o vakanın ET Dice'ı 0 olur.
- **Ortalama ne kadar kesin?** `src/brats/test_stats.py` hasta başına sonuçlardan %95 güven aralığı hesaplar (bootstrap). İlk modelde ET ortalaması 0,719, aralık 0,641-0,790. Aralık grubun ortalaması içindir, tek bir hastanın güveni değildir.
- **Hacim hatası (cm³).** `mean_error` işaretlidir (artı: model fazla çiziyor); `median_abs_error` hatanın olağan büyüklüğüdür. Bu ölçüm ilk test koşusundan sonra eklendi; yayımlanmış bir sonucu yok.
- **Val ile test arasındaki fark** küçük olmalı. Test belirgin düşükse model val'e fazla uymuş demektir.
- **`history.json`:** `train_loss` düşerken `val_dice_mean` artmayı bırakıp düşmeye başlarsa ezber (overfitting) başlamıştır; `best_model.pt` zaten en iyi noktayı tutar.

**İlk modelin sonucu (55 test hastası):**

| Bölge | Ortalama Dice (%95 GA) | Medyan | 0,5'in altında | Dice 0 |
|---|---|---|---|---|
| WT | 0,910 (0,895-0,924) | 0,923 | 0 | 0 |
| TC | 0,825 (0,766-0,878) | 0,915 | 6 | 0 |
| ET | 0,719 (0,641-0,790) | 0,848 | 9 | 5 |

ET'de ortalama ile medyan arasındaki fark büyüktür: çoğu hastada sonuç iyidir, beş hastada ise bölge hiç tutmamıştır. Bunların ikisinde model bölgeyi yanlış yere çizmiş, üçünde bölge yalnızca tahminde ya da yalnızca uzman maskesinde var. Yalnızca ortalamaya bakan bunu göremez.

## 9. Bu modelin sınırları

Bunları bilmeden kimseye gösterme:

1. **Yalnızca BraTS gibi hazırlanmış veride çalışır.** Hastaneden gelen ham DICOM serileri hizalanmamış, kafatası çıkarılmamış ve farklı çözünürlüktedir. Model onlarda güvenilir değildir. Gerçek kullanım için DICOM → NIfTI dönüşümü, hizalama ve kafatası çıkarma adımları gerekir; bu ayrı bir iştir.
2. **Dört sekansın dördü de gerekir.** Bu, ilk (v2) modelin sınırıdır. v3 ve v4.2 eksik sekansla da çalışır, ama daha zayıftır (11. ve 13. bölüm).
3. **Yalnızca glioma görmüştür.** Menenjiyom, metastaz, inme, MS plağı gibi başka durumları tanımaz; onlara da "tümör" diyebilir ya da hiçbir şey demeyebilir.
4. **Sağlıklı beyin görmemiştir.** Eğitim verisindeki her hastada tümör vardır. Model "tümör var mı yok mu" sorusuna cevap vermek için eğitilmedi; "tümör nerede" sorusuna cevap veriyor.
5. **Tek bir veri setinde ölçülmüş başarı, başka hastanelerin verisine genellenmeyebilir.** Doktor kullanımından önce dış veriyle doğrulama ve etik kurul/regülasyon süreci gerekir.

## 10. Dosyalar

| Dosya | Görevi |
|---|---|
| `src/brats/data.py` | Vakaları bulma, hasta bazlı ayrım, etiket ↔ bölge dönüşümü |
| `src/brats/orientation.py` | Eksen sırasını LPS'ye çevirme ve geri alma |
| `src/brats/transforms.py` | Yükleme, normalizasyon, parça kesme, veri çoğaltma |
| `src/brats/model.py` | SegResNet, checkpoint kaydetme/yükleme, kayan pencereli tahmin, TTA |
| `src/brats/train.py` | Eğitim döngüsü, v2 ve v3 tarifleri |
| `src/brats/cache.py` | Hazırlanmış hastalar (hızlı eğitim) ve tümöre nişanlı parçalar |
| `src/brats/augment.py` | Kartta yapılan artırma, sekans düşürme |
| `src/brats/tune.py` | Temizlik sınırlarını doğrulama hastalarında seçme |
| `src/brats/paired.py` | Eski-yeni farkı, hasta hasta, %95 aralıkla |
| `src/brats/missing_table.py` | 15 sekans kombinasyonunun tablosu |
| `src/brats/external.py` | UCSF-PDGM hastalarında dış doğrulama |
| `src/brats/label_gap.py` | UCSF kaybını etiket tanımı ve model hatası diye ayırma |
| `src/brats/evaluate.py` | Ayrılmış hastalarda Dice, HD95 ve hacim hatası raporu |
| `src/brats/test_stats.py` | Test sonuçlarının güven aralığı ve kötü sonuç sayıları |
| `src/brats/stability.py` | Aynalanmış görünümlerde çizimin değiştiği yerler |
| `src/brats/analysis.py` | Maskeden odak, hacim, çap, taraf |
| `src/brats/predict.py` | Tek hastada tahmin, maske ve hacim çıktısı |
| `src/brats/metrics.py` | Dice, HD95 ve hacim (cm³) hesapları |
| `src/brats/postprocess.py` | İsteğe bağlı küçük parça temizleme, iç içe bölge kuralı |
| `src/brats/model_card.py` | Gerçek sonuç dosyalarından Türkçe model kartı (`MODEL_KARTI.md`) |
| `src/brats/synthetic.py` | Hattı denemek için sahte veri üretici |
| `tests/test_brats_*.py`, `tests/test_test_stats.py` | Yukarıdakilerin testleri |

## 11. v3 tarifi: neyi, neden değiştirdik

> **Durum:** Model 25 Aralık 2026'da bu tarifle eğitildi (494 epoch, iki Kaggle oturumu) ve 3.1 sürümünün modeliydi; güncel model v4.2'dir (13. bölüm). Sonuç bölümün sonundadır. Aşağıdaki gerekçeler eğitimden önce yazıldı; hangi değişikliğin ne kadar katkı yaptığını ayrı ayrı ölçmedik.

### Eski model nerede yanılıyor?

Kaynak: `results/segresnet_brats2020/test_per_case.csv` (55 hasta).

| Gözlem | Sayı |
|---|---|
| ET Dice 0,5'in altında | 9 hasta; kaybedilen toplam ET Dice'ının yarısı bu 9 hastadan |
| ET Dice tam 0 | 5 hasta: 3'ünde bölge yalnızca tahminde ya da yalnızca uzman maskesinde var, 2'sinde ikisinde de var ama hiç örtüşmüyor |
| ET doğru şekilde boş | 2 hasta (Dice 1) |
| TC Dice 0,5'in altında | 6 hasta; aynı hastalarda WT 0,74-0,94 |
| Kaybedilen toplam TC Dice'ı | en kötü 9 hasta, kaybın %56'sı |
| TC ve ET birlikte kötü (ikisi de < 0,5) | 5 hasta (086, 148, 232, 281, 361) |
| Uzakta uydurma parça | 1 hastada (086) üç bölgenin de HD95'i 70 mm'nin üstünde; 218'de WT 48 mm |
| 260-335 numaralı 10 hasta | ET ortalaması 0,45; kalan 45 hastada 0,78 |

Okuması: model tümörü buluyor (WT iyi), **içini** karıştırıyor. Hatalar her hastaya yayılmış küçük sınır hataları değil, az sayıda hastada büyük hatalar: çekirdeği ödemden ayıramama ve kontrast tutmayan ya da çok az tutan tümörlerde ET'yi uydurma veya kaçırma.

Bilmediklerimiz: Bu CSV'de hacim yok, bu yüzden "küçük ET" ile "hiç ET yok" kesin ayrılamıyor. 260-335 aralığının düşük dereceli (LGG) hastalar olduğunu hatırlıyoruz ama veri dosyasından doğrulamadık. Yeni `evaluate` ikisini de ölçer: `test_summary.json` içindeki `groups` ET'si olmayan, 1 cm³'ten küçük olan ve büyük olan hastaları, `name_mapping.csv` varsa dereceyi de ayrı verir.

### Bulduğumuz somut bir eğitim kusuru

Eski kayıp, parçada ET **yoksa** ET çıktısına hiç eğim vermiyordu: örtüşme 0 olduğu için kayıp ne çizilirse çizilsin 1'dir ve türevi 0'dır. Yani model, ET'si olmayan bir hastada uydurduğu ET için hiç uyarılmadı. `tests/test_brats_training_v3.py` bunu gösterir (`test_only_the_new_loss_punishes_an_invented_region`). Bu, yukarıdaki hataların bir bölümünü açıklayabilir; ne kadarını, eğitim gösterecek.

### Değişiklikler

| Değişiklik | Hangi soruna karşı | Ayar |
|---|---|---|
| Dice + çapraz entropi, Dice grup (batch) üzerinden | ET'siz parçada uydurmanın bedeli olsun | `--loss dice_ce` |
| Tümöre nişanlı parça: nekroz, ödem ve ET eşit olasılıkla | küçük ET'nin sık görülmesi | `--tumour-crop 0.67` |
| Güçlü artırma: dönme, ölçek; her sekansa ayrı kontrast, gama, bulanıklık, kalın kesit, gürültü | az hasta, tek veri seti; başka cihazlar | `--strong-augment` |
| Sekans düşürme: hastaların yarısından 14 eksik kombinasyondan biri; en az bir sekans hep kalır | eksik sekansla çalışabilme | `--modality-dropout 0.5` |
| 16 yerine 32 filtre (4,7 M yerine 18,8 M ağırlık) | iç bölgeleri ayırma gücü | `--init-filters 32` |
| Ağırlık ortalaması (EMA) | adımlar arası oynaklık | `--ema-decay 0.999` |
| Beyne kırpma, pencere ortasına ağırlık (Gauss) | boş havada zaman kaybı; pencere kenarı hataları | checkpoint'e yazılır |
| Isınma + kosinüs, AdamW, gradyan sınırı | büyük ağda güvenli başlangıç | `--warmup-epochs 5` |
| Hazır önbellek (float16), iki kart, karışık hassasiyet | aynı sürede daha çok adım | `--cache-dir`, `torchrun` |

Hepsi bir arada `--recipe v3`. Seçeneksiz komut eski (v2) tarifidir. Beyin kırpıldıktan sonra 128'lik parça beynin çoğunu zaten kapladığı için nişanlı kırpmanın etkisi sınırlı olabilir.

**Bedeli olabilecek seçim:** Sekans düşürme modelin gücünün bir bölümünü eksik kombinasyonlara harcatır; dört sekanslı sonuç bu yüzden bir miktar düşebilir. Değiş tokuşu 15 satırlık tablo ve eski-yeni karşılaştırması birlikte gösterecek.

### Dürüstlük notu

`split.json` aynıdır; 55 test hastası eğitimde, epoch seçiminde ve temizlik sınırlarının seçiminde kullanılmaz. Ama tarifi, eski modelin **bu 55 hastadaki** hatalarına bakarak tasarladık. Bu, aynı 55 hastadaki farkı yeni modelin lehine hafifçe iyimser yapabilir. Bundan etkilenmeyen ölçüm 12. bölümdeki dış doğrulamadır.

### Komutlar

```bash
python -m src.brats.cache --data-dir <BraTS> --cache-dir /tmp/brats_cache --split runs/v3/split.json
torchrun --standalone --nproc-per-node 2 -m src.brats.train --recipe v3 --resume \
    --data-dir <BraTS> --out-dir runs/v3 --cache-dir /tmp/brats_cache --fit-hours 14 --max-hours 8
python -m src.brats.tune --data-dir <BraTS> --checkpoint runs/v3/best_model.pt --split runs/v3/split.json --out runs/v3/postprocess_val.json
python -m src.brats.evaluate --data-dir <BraTS> --checkpoint runs/v3/best_model.pt --split runs/v3/split.json \
    --out-dir runs/v3/eval --compare-to results/segresnet_brats2020/test_per_case.csv
python -m src.brats.evaluate --data-dir <BraTS> --checkpoint runs/v3/best_model.pt --split runs/v3/split.json \
    --out-dir runs/v3/eval --missing-table
```

Eğitimden önce `results/segresnet_brats2020/split.json` dosyasını `runs/v3/split.json` olarak kopyala. `notebooks/kaggle_egitim_v3.ipynb` bunların hepsini kendisi yapar.

**Kaldığı yerden sürme.** Her epoch'un rastgeleliği yalnızca (tohum, epoch, adım) üçlüsünden türer. İşlemcide, her epoch'ta kesilip sürdürülen bir eğitim kesintisiz olanla bit bit aynı ağırlıkları verdi (test edilir). Ekran kartında son basamaklar her koşuda biraz oynar.

**Epoch sayısı.** `--fit-hours` verilince ilk 3 epoch'ta hız ölçülür, epoch sayısı bir kez hesaplanır ve `last_model.pt` içinde saklanır.

**Temizlik sınırları** (`tune.py`). Çok küçük ET'yi silme ve küçük parça temizleme eşikleri yalnızca doğrulama hastalarında seçilir. Bir eşik, doğrulama Dice'ını en az 0,005 artırmıyorsa ya da tek bir hastada gerçekten var olan ve bulunan bir bölgeyi yok ediyorsa kabul edilmez. Seçilen değer modele yazılır; `predict`, `evaluate` ve arayüz aynısını kullanır.

### Eksik sekansla tahmin

`predict_case` dört yolu eskisi gibi alır; eksik olanın yerine `None` yazılabilir ya da `{"flair": yol, "t1ce": yol}` gibi bir sözlük verilebilir. Checkpoint'te `config.supports_missing` yoksa (eski v2 modeli) Türkçe bir hata verilir ve hiçbir maske yazılmaz. T1ce olmadan ET'nin görüntüde doğrudan karşılığı yoktur; o durumda çizilen ET'ye tabloya bakmadan güvenme.

### Eski-yeni farkı nasıl okunur?

`paired.py` her hastada yeni eksi eski farkını alır ve ortalama farkın %95 aralığını bootstrap ile hesaplar. **Aralık 0'ı içeriyorsa "bu testte fark gösterilemedi" denir; "daha iyi" denmez.** 55 hastada küçük farklar görünmeyebilir.

İki model aynı kuralla puanlanır: temizlik sınırları 0 ise ham çıktı. Yeni modelin sınırı 0'dan büyük seçilirse onun bölgeleri ayrıca iç içe
yerleştirilir, eskisininki yerleştirilmez. Yerleştirmenin tek başına etkisi v2 modeliyle 8 MSD hastasında ölçüldü: ortalama Dice'ta en çok 0,0003.

### Süre

Aşağıdakiler eğitimden önce yapılan hesaplardır. Gerçekte iki T4 ile iki oturumda 494 epoch tamamlandı; bir epoch ortalama 93 saniye sürdü.

- Eski eğitim: epoch başına ortalama 349 s (`history.json`; tek T4, 16 filtre, her epoch'ta 55 tam doğrulama).
- **Tahmin:** v3'te bir epoch kabaca **2-6 dakika**. Üst uç hesabı: işlem sayısı ağdan sayıldı (128³ parça başına ileri geçiş 16 filtrede 296, 32 filtrede 1169 GFLOP; eğitim adımı 3 katı sayıldı). Eski epoch 523 TFLOP'u 349 saniyede bitirdi. Aynı hızla ve iki kartla v3 epoch'u yaklaşık 300 s eğitim, 5 epoch'ta bir yaklaşık 170 s doğrulama eder. Eski koşu dosya okumayı da beklediği için gerçek hız daha yüksek olabilir.
- Üst uçta 14 saate yaklaşık 140 epoch sığar. Gerçek sayıyı defter ilk 3 epoch'tan sonra yazar.
- Bellek tahmini: 32 filtrede parça başına saklanan ara değerler 32 bitte 4,8 GB (işlemcide sayıldı); karışık hassasiyetle kart başına 2 parçanın 16 GB'a sığması beklenir. Sığmazsa defter 1 parçayla sürdürür.

**İşlemcide tahmin süresi.** Bir örnek hastada, 4 çekirdekli sunucuda (Xeon 2,1 GHz) ölçüldü. Makine o sırada başka işlerle paylaşılıyordu; bu yüzden duvar saati değil işlemci süresi daha güvenilirdir:

| Model | Pencere | Tek iş parçacığında işlemci süresi (hasta başına, ölçüm dahil) |
|---|---|---|
| v2 (16 filtre, kırpmasız) | 18 | 94 s |
| v3 boyutu (32 filtre, beyne kırpılmış; eğitilmemiş ağırlık) | 8 | 125 s |

Dört iş parçacığıyla v2'nin bir penceresi makine sakinken 1,8-2,4 s sürdü; 18 pencereden hesapla hasta başına yaklaşık 32-44 s eder. Meşgul makinede (yük 11-16) aynı iş 141-187 s sürdü.

Dört çekirdekte ~200 hasta için en verimlisi, her biri tek iş parçacıklı **4 ayrı süreçtir**; tek sürecin 4 iş parçacığı çekirdekleri tam kullanamaz. Boş makinede hesapla v3 için yaklaşık 1,7 saat, v2 için 1,3 saat; süreç başına en çok 2,2 GB bellek.

```bash
for i in 0 1 2 3; do python -m src.brats.external ... --threads 1 --shard $i/4 & done; wait
python -m src.brats.external ... --max-hours 0      # bütün hastaların tablosunu yazar
```

### Sonuç (aynı 55 test hastası)

| Bölge | v2 | v3 | Fark (%95 aralık) |
|---|---|---|---|
| WT | 0,910 | 0,921 | +0,011 (+0,004 ile +0,019) |
| TC | 0,825 | 0,873 | +0,048 (+0,023 ile +0,080) |
| ET | 0,719 | 0,746 | +0,027 (+0,004 ile +0,051) |
| **Ortalama** | **0,818** | **0,847** | **+0,029 (+0,013 ile +0,047)** |

47 hastada daha iyi, 8 hastada daha kötü. HD95 ortalaması (üç bölgenin ortalaması) 8,38 mm'den 4,99 mm'ye indi. Temizlik sınırlarının ikisi de doğrulama hastalarında 0 seçildi.

Düzelmeyenler:
- ET 0,5'in altında kalan hasta sayısı değişmedi (9); tam 0 olan 5'ten 6'ya çıktı.
- ET'si hiç olmayan üç hastada (272, 281, 330) model hâlâ birkaç voksel ET çiziyor. Hacim çok küçüldü (281'de 10,3 cm³'ten 0,08 cm³'e), ama Dice yine 0'dır.
- Gerçek ET'si olan iki hastada (298: 0,09 cm³, 323: 4,67 cm³) model hiç ET çizmedi. v2 burada bir şey çiziyordu: 298'de kısmen doğru yerde, 323'te tamamen yanlış yerde.
- Mutlak hacim hatasının medyanı TC'de 3,36'dan 2,40'a, WT'de 5,35'ten 4,89 cm³'e indi; ET'de 2,12'den 2,71 cm³'e çıktı. ET'de hasta başına ortalama fark ise v3 lehinedir ama aralığı 0'ı içerir.

**Eksik sekansla (ortalama Dice, aynı 55 hasta):**

| Verilen sekanslar | WT | TC | ET |
|---|---|---|---|
| FLAIR + T1 + T1ce + T2 | 0,921 | 0,873 | 0,746 |
| FLAIR + T1 + T1ce | 0,915 | 0,868 | 0,748 |
| FLAIR + T1 + T2 | 0,915 | 0,791 | 0,546 |
| FLAIR + T1ce + T2 | 0,920 | 0,873 | 0,746 |
| T1 + T1ce + T2 | 0,889 | 0,872 | 0,784 |
| FLAIR + T1 | 0,910 | 0,776 | 0,512 |
| FLAIR + T1ce | 0,914 | 0,865 | 0,746 |
| FLAIR + T2 | 0,914 | 0,788 | 0,568 |
| T1 + T1ce | 0,807 | 0,862 | 0,772 |
| T1 + T2 | 0,881 | 0,770 | 0,535 |
| T1ce + T2 | 0,886 | 0,868 | 0,784 |
| FLAIR | 0,903 | 0,750 | 0,469 |
| T1 | 0,797 | 0,731 | 0,454 |
| T1ce | 0,784 | 0,850 | 0,768 |
| T2 | 0,876 | 0,761 | 0,499 |

T1ce olmadan ET belirgin biçimde düşer. Kaynak: `results/segresnet_v3/`.

## 12. Dış doğrulama: UCSF-PDGM

> **Durum:** v2 modeli 24 Aralık, v3 modeli 26 Aralık 2026'da ana gruptaki 202 hastanın hepsinde ölçüldü (sonuçlar bölümün sonunda); güncel model v4.2'nin sonucu 13. bölümdedir. BraTS 2021'de de bulunan 293 hasta ölçülmedi. Veri: Hugging Face `MedOtter/UCSF-PDGM`, sürüm `e937221`.

Aynı veri setindeki başarı başka hastaneye geçmeyebilir. `external.py` modeli UCSF hastalarında ölçer. Kurallar **ilk ölçümden önce** sabitlendi:

| | Karar |
|---|---|
| Ana grup | Metadata'da `BraTS21 ID` **olmayan** hastalar |
| Ayrı grup | Kimliği olanlar; ana sonuca karıştırılmaz |
| Ana ölçüt | Hasta başına TC, WT, ET Dice ortalaması; bunun hastalar üzerinden ortalaması ve bootstrap %95 aralığı |
| Ayar | Dört sekans, TTA kapalı, temizlik sınırları modelin içindekiler; UCSF'ye bakıp hiçbir şey değiştirilmez |
| İkincil | Bölge bölge Dice, HD95, hacim hatası; aynı hastalarda eski-yeni farkı |
| Hasta | Hasta başına bir satır; takip çekimleri (`_FU`) dışarıda ve listede |

Neden bu ana grup? BraTS 2021 koleksiyonunda UCSF hastaları da vardır; bizim eğitim verimiz BraTS 2020'dir. Örtüşme beklemiyoruz ama kanıtlayamadığımız için en temiz grubu ana grup yaptık.

**Etiket denetimi.** Beklenen değerler 1 (nekrotik çekirdek), 2 (ödem), 4 (kontrast tutan). Başka bir değer (örneğin 3) çıkarsa hasta ölçülmez ve sebebi yazılır; ilk 5 hastanın hepsi böyleyse koşu durur. Ayrıca etiket 4'ün T1c'de 1 ve 2'den parlak olup olmadığına bakılır: hastaların %70'inden azında böyleyse özet `suspicious` der ve sonuç kullanılmaz.

**Belirsizlikte durur.** Aynı hastanın iki klasörü, aynı türden iki dosya, herkeste tam olmayan dosya türü (`T1` / `T1_bias`), metadata'da bulunmayan hasta birer hatadır. Farklı ızgara, 1 mm olmayan voksel ya da kafatası duran görüntü (sıfır voksel oranı %40'ın altında) olan hasta ölçülmez, listelenir.

```bash
python -m src.brats.external --data-dir <UCSF-PDGM> --metadata UCSF-PDGM-metadata.csv \
    --checkpoint runs/v3/best_model.pt --out-dir runs/v3/external
```

Çıktılar: `external_summary.json` (iki grup, hasta listeleri, denetimler), `external_per_case.csv`, `patients/` (hasta başına bir dosya; kesilen koşu buradan sürer). Kaggle için: `notebooks/kaggle_dis_dogrulama.ipynb`.

### v3 modelinin sonucu (202 hasta, ana grup)

**Önceden sabitlenen ana ölçüt: ortalama Dice 0,690 (%95 aralık 0,654-0,726).** Aynı hastalarda v2'ye göre fark **+0,051 (+0,032 ile +0,070)**; 146 hastada daha iyi, 54 hastada daha kötü. Kendi testimizde bu değer 0,847'dir: başka hastaneye geçerken hâlâ belirgin bir düşüş var.

| Bölge | v2 | v3 (%95 aralık) | Fark (%95 aralık) |
|---|---|---|---|
| WT | 0,880 | 0,899 (0,878-0,917) | +0,019 (+0,010 ile +0,030) |
| TC | 0,489 | 0,502 (0,438-0,565) | +0,013 (-0,004 ile +0,029): fark gösterilemedi |
| ET | 0,549 | 0,670 (0,615-0,723) | +0,121 (+0,069 ile +0,174) |

Dereceye göre (v2 sonucu görüldükten sonra seçilen ayrım):

| Derece (WHO) | Hasta | WT | TC | ET | v2'ye göre ortalama fark |
|---|---|---|---|---|---|
| 4 | 103 | 0,921 | 0,901 | 0,864 | +0,034 (+0,024 ile +0,046) |
| 2 ve 3 | 99 | 0,876 | 0,087 | 0,468 | +0,069 (+0,034 ile +0,104) |

- ET'si olmayan 75 hastada uydurma ET 59'dan 39'a indi. Bu gerçek bir iyileşmedir ama hata bitmedi.
- Kaçırma: gerçek ET'si yaklaşık 1 cm³ olan iki hastada (0243, 0357) v3 ET'yi hiç tutturamadı.
- Düşük derecede TC değişmedi; aşağıda anlatılan etiket farkı burada da geçerlidir.
- Uzman maskesi 2 cm³'ten küçük olan üç hastada (0255, 0491, 0500) tümör bütünüyle kaçırıldı.

Hasta başına değerler: `results/segresnet_v3/external_ucsf_pdgm/`.

**Kaybın kaynağı (27 Aralık 2026, sonradan yapılan tanı; 0,690'ın yerine geçmez).** Derece 2-3'te modelin yanlış TC voksellerinin %97'si UCSF'nin "ödem" etiketine düşüyor: tanım farkı. İki tanımda da ortak olan WT ve ET'nin ortalaması aynı derecede kendi testimizden düşük değil (derece 4: 0,892, kendi HGG'miz 0,871; derece 2-3: 0,672, kendi LGG'miz 0,664, yalnızca 10 hasta). Kalan gerçek hata derece 2-3'teki ET'dir: ET'si olmayan 75 hastanın 39'unda uydurma, olan 24 hastanın 7'sinde kaçırma. Ayrıntı: [ayrıştırma belgesi](superpowers/specs/2026-12-27-ucsf-etiket-ayristirma.md).

### v2 modelinin sonucu (202 hasta, ana grup)

**Önceden sabitlenen ana ölçüt: ortalama Dice 0,639 (%95 aralık 0,602-0,677).** Kendi testimizde (55 BraTS2020 hastası) bu değer 0,818'di. Yani başarı başka hastaneye olduğu gibi geçmedi.

| Bölge | Ortalama Dice (%95 aralık) | Medyan | 0,5 altı |
|---|---|---|---|
| WT | 0,880 (0,856-0,902) | 0,932 | 8 |
| TC | 0,489 (0,426-0,551) | 0,633 | 98 |
| ET | 0,549 (0,493-0,606) | 0,797 | 77 |

**Neden? (Sonuç görüldükten sonra yapılan inceleme; ana sonucun yerine geçmez.)**

| Derece (WHO) | Hasta | WT | TC | ET |
|---|---|---|---|---|
| 4 | 103 | 0,902 | 0,866 | 0,817 |
| 3 | 43 | 0,865 | 0,145 | 0,275 |
| 2 | 56 | 0,849 | 0,061 | 0,268 |

- Bu grup dereceye göre dengeli değildir: BraTS 2021'e alınan 293 UCSF hastasının hepsi derece 4 olduğu için derece 2 ve 3'ün tamamı ana gruptadır.
- **Çekirdek (TC):** Uzman, kontrast tutan bölge çizmediği 75 hastanın çoğunda çekirdek de çizmemiş (medyan 0 cm³); model medyan 20 cm³ çizmiş. Etiket tanımı farklıdır: [BraTS 2020](https://www.med.upenn.edu/cbica/brats2020/data.html)'de kontrast tutmayan tümör etiket 1'e (çekirdek), BraTS 2021 tanımında ([makale](https://arxiv.org/pdf/2107.02314)) etiket 2'ye girer. Farkın büyük bölümünün buradan geldiğini düşünüyoruz; hasta hasta doğrulanmadı.
- **Kontrast tutan (ET):** Bu 75 hastanın 59'unda model yine de kontrast tutan yer işaretledi (medyan 0,15 cm³, 11 hastada en az 0,5 cm³). Bu gerçek bir model hatasıdır. Hiç yokken tek voksel bile Dice'ı 0 yapar.

Hasta başına değerler: `results/segresnet_brats2020/external_ucsf_pdgm/`. Bu 202 hasta hiçbir eğitimde ya da ayar seçiminde kullanılmamalıdır; yoksa sonraki modeller için temiz bir dış test kalmaz.

## 13. v4.2: yeni veri, yeni etiket tanımı (güncel model)

v3'ün UCSF'teki kaybı iki parçaya ayrıldı (12. bölümün sonu): etiket tanımı farkı ve derece 2-3'te kontrast tutan bölge (ET) hatası. v4.2 ikisine de dokunur:

- **Tanım:** eğitimdeki bütün maskeler BraTS 2021 tanımındadır. Kontrast tutmayan tümör çekirdeğe değil, ödemle birlikte 2 numaralı etikete girer. **Bu yüzden v4.2'nin çekirdek hacmi v3'ünkiyle aynı şeyi ölçmez.**
- **Veri:** BraTS 2023 GLI'den eski tanımla çizilmemiş hastalar ve UTSW-Glioma'nın elle düzeltilmiş 362 hastası. Eğitim 886, doğrulama 117, test 145 hasta (önceki 55 hasta ve 90 UTSW hastası).
- **Örnekleme:** ET'si olan derece 2-3 hastaları ve küçük ET'ler eğitimde daha sık gösterildi. Ağ ve kayıp v3 ile aynıdır.
- **Küçük parça temizliği:** 30 vokselden (1 mm vokselde 0,03 cm³) küçük parçalar silinir. Sınır doğrulama hastalarında seçildi ve model dosyasının içindedir; program da aynısını uygular.

Aynı hastalarda v3 ile karşılaştırma. İki tanımda da aynı anlama gelen WT ve ET kullanılır:

| Grup | Ölçüt | v3 | v4.2 | Fark (%95 aralık) |
|---|---|---|---|---|
| UCSF derece 2-3 (99) | ET Dice | 0,468 | 0,767 | +0,299 (+0,208 ile +0,392) |
| Bunların ET'si olan 24'ü | ET Dice | 0,430 | 0,538 | +0,108 (+0,031 ile +0,196) |
| Bunların ET'si olan 24'ü | tamamen kaçırılan ET | 7 | 4 | |
| Bunların ET'si olmayan 75'i | uydurulan ET | 39 | 12 | |
| UCSF derece 4 (103) | (WT+ET)/2 | 0,892 | 0,893 | +0,000 (-0,005 ile +0,004): fark yok |
| Önceki 55 test hastası | (WT+ET)/2 | 0,834 | 0,859 | +0,026 (-0,001 ile +0,059): fark gösterilemedi |
| UTSW testi (90) | ET Dice | 0,752 | 0,856 | +0,104 (+0,046 ile +0,171) |

UCSF'nin 202 hastasında v4.2: WT 0,912, TC 0,788, ET 0,815; ortalama 0,839 (%95 aralık 0,809-0,866). Derece 4'te 0,923 / 0,917 / 0,862, derece 2-3'te 0,901 / 0,654 / 0,767.

**Eksik sekansla (ortalama Dice, 145 test hastası):**

| Verilen sekanslar | WT | TC | ET |
|---|---|---|---|
| FLAIR + T1 + T1ce + T2 | 0,910 | 0,785 | 0,835 |
| FLAIR + T1 + T1ce | 0,900 | 0,772 | 0,824 |
| FLAIR + T1 + T2 | 0,909 | 0,548 | 0,433 |
| FLAIR + T1ce + T2 | 0,910 | 0,789 | 0,844 |
| T1 + T1ce + T2 | 0,860 | 0,752 | 0,808 |
| FLAIR + T1 | 0,900 | 0,541 | 0,431 |
| FLAIR + T1ce | 0,900 | 0,777 | 0,830 |
| FLAIR + T2 | 0,907 | 0,531 | 0,406 |
| T1 + T1ce | 0,727 | 0,719 | 0,759 |
| T1 + T2 | 0,858 | 0,538 | 0,425 |
| T1ce + T2 | 0,860 | 0,742 | 0,789 |
| FLAIR | 0,890 | 0,512 | 0,400 |
| T1 | 0,711 | 0,471 | 0,362 |
| T1ce | 0,704 | 0,696 | 0,752 |
| T2 | 0,848 | 0,528 | 0,443 |

T1ce olmadan ne çekirdeğe ne ET'ye güvenilir. Eksik T2 ya da T1 sonucu az değiştirir.

**Bu sayıları okurken:**
- TC ve üç bölgeli ortalamadaki artış başarı sayılmaz: v3 başka bir etiket tanımıyla eğitildi, artışın çoğu tanımdan gelir.
- Test iki kez kullanıldı. v4 ilk bakışta kaçırılan ET şartında kaldı; v4.2 o sonuca bakılarak tasarlandı ve önceden yazılmış altı şartın altısını tuttu. Bu, bağımsız ve yeni bir testte doğrulama değildir. Bu testle başka deneme yapılmayacak.
- UTSW'nin ET'li 10 derece 2-3 hastasında ET Dice 0,732'den 0,675'e **düştü** (-0,057; -0,123 ile -0,001).
- Derece 2-3'te ET'si olan hastalarda 0,538 hâlâ düşüktür. Bu grupta çizim mutlaka elle kontrol edilmelidir.

Kurallar ve ayrıntı: [tasarım](superpowers/specs/2026-12-29-v4.2-tasarim.md), [sonuç](../results/segresnet_v42/README.md).
