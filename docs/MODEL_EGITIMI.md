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
| 2 | Ödem |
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
2. **Dört sekansın dördü de gerekir.** Biri eksikse model çalışmaz.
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
| `src/brats/train.py` | Eğitim döngüsü |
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
