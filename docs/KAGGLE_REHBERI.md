# Kaggle'da ilk model eğitimi: adım adım

> **Durum:** İlk model Aralık 2026'da bu yolla eğitildi ve ölçüldü ([`MODEL_KARTI.md`](MODEL_KARTI.md)). v3 modeli de 25 Aralık 2026'da 12. bölümdeki yolla eğitildi; güncel model odur. İkisini de yeniden eğitmen gerekmez. v3 modelini nasıl eğittiğimizi görmek için [12. bölüme](#12-v3-modelini-eğitmek) geç. Eğitilmiş modeli yeniden ölçmek için doğrudan [11. bölüme](#11-eğitilmiş-modeli-yeniden-ölçme) geç.

Bu rehber, daha önce Kaggle'da hiç model eğitmemiş biri için yazıldı. Sonunda elinde kendi eğittiğin `best_model.pt` dosyası ve test hastalarındaki başarı raporu olacak.

Kaggle arayüzü zaman zaman değişir; düğmelerin yeri ya da adı burada yazandan biraz farklı çıkabilir. Mantık aynıdır.

## 0. Kaggle bu işte ne işe yarıyor?

Model eğitmek için güçlü bir ekran kartı (GPU) gerekir. Kaggle, tarayıcıdan kullanabildiğin, içinde GPU olan bir bilgisayarı belirli bir süre ücretsiz verir. Senin bilgisayarında hiçbir şey çalışmaz; kod Kaggle'ın makinesinde koşar.

Bilmen gereken dört kavram:

| Kavram | Ne demek |
|---|---|
| **Notebook (defter)** | Kod hücrelerinden oluşan sayfa. Her hücreyi ayrı ayrı çalıştırırsın, çıktısı altında görünür. |
| **Session (oturum)** | Defteri açtığında sana ayrılan geçici makine. Kapanınca içindeki her şey silinir. |
| **Input (girdi)** | Deftere bağladığın veri setleri. `/kaggle/input/` altında, yalnızca okunabilir. |
| **Output (çıktı)** | `/kaggle/working/` klasörü. Buraya yazdıkların, defteri "Save Version" ile kaydedersen saklanır. |

Sınırlar (hesabında görünen değer esastır, değişebilir):

- Haftalık GPU kotası vardır, genelde 30 saat civarı. Kalan süreyi profilinde ve defterin sağ panelinde görürsün.
- Tek bir oturumun azami süresi vardır (kaynaklar 9 ile 12 saat arasında değer veriyor). Bu yüzden eğitimi 8 saatte kendiliğinden durduracak şekilde ayarladık.
- GPU'yu açabilmek için hesabını telefonla doğrulaman gerekir.
- Defter açık kaldığı sürece, kod çalışmasa bile kota harcanır. İşin bitince oturumu kapat.

## 1. Hesap ve telefon doğrulama

1. kaggle.com'da hesap aç (ya da giriş yap).
2. Sağ üstteki profil resmi → **Settings**.
3. **Phone Verification** bölümünde telefon numaranı gir, SMS ile gelen kodu yaz.

Bunu yapmadan GPU ve internet ayarları defterde görünmez.

## 2. Defteri oluştur

Hazır defter repoda duruyor: `notebooks/kaggle_egitim.ipynb`.

1. GitHub'da bu dosyayı aç ve bilgisayarına indir (Download raw file).
2. Kaggle'da sol menüden **Create → New Notebook**.
3. Açılan defterde üst menüden **File → Import Notebook** seç, indirdiğin `.ipynb` dosyasını yükle.

Artık defterde açıklamalı hücreler görünmeli.

## 3. Veriyi bağla

1. Defterin sağ panelinde **Input** bölümünde **Add Input**'a bas.
2. Arama kutusuna `BraTS2020` yaz. Sonuçlardan "BraTS2020 Dataset (Training + Validation)" gibi, içinde `BraTS2020_TrainingData` klasörü olan bir veri seti seç ve ekle.
3. Sağ panelde veri setinin klasörlerini açıp bak: `BraTS20_Training_001`, `BraTS20_Training_002` ... diye giden hasta klasörleri ve her birinin içinde `_flair`, `_t1`, `_t1ce`, `_t2`, `_seg` dosyaları olmalı.

Veri seti senin makinene inmez; Kaggle onu deftere doğrudan bağlar.

Yolu elle yazmana gerek yok: defterin 3. hücresi hasta klasörlerini kendisi bulur ve kaç hasta bulduğunu yazar. 369 görmelisin.

## 4. Ayarlar

Sağ panelde **Session options** (ya da **Settings**) altında:

- **Accelerator:** `GPU T4 x2`. (Bu defter iki karttan yalnızca birini kullanır; bu normal. v3 defteri ikisini de kullanır.)
  - **`GPU P100` seçme.** Mart 2026'dan beri Kaggle'daki hazır PyTorch, P100 gibi eski (Pascal) kartları desteklemiyor; eğitim `no kernel image is available for execution on the device` hatasıyla durur. Kaggle bunu düzeltirse P100 yeniden kullanılabilir, ama emin olmadığın sürece T4 x2 seç.
- **Internet:** açık. Kodu GitHub'dan çekmek ve MONAI'yi kurmak için gerekli.
- **Persistence:** olduğu gibi bırak.

## 5. Önce etkileşimli deneme (yaklaşık 15-20 dakika)

Bu aşamada hücreleri tek tek, elle çalıştırıyorsun. Bir hücreyi çalıştırmak için içine tıkla ve **Shift + Enter**'a bas. Solundaki `[ ]` işareti çalışırken `[*]`, bitince `[1]` gibi bir sayı olur.

Sırayla:

1. **Hücre 1 (ekran kartı):** Kart adını ve `CUDA: True` yazısını gör. `False` ise Accelerator kapalıdır.
2. **Hücre 2 (kod ve kütüphaneler):** Repoyu indirir, MONAI'yi kurar. Bir iki dakika sürer.
3. **Hücre 3 (veri):** `369 hasta klasörü bulundu` yazmalı.
4. **Hücre 4 (devam):** İlk seferde "Önceki eğitim yok" der. Normal.
5. **Hücre 5 (kısa deneme):** 40 hasta, 2 epoch. Şuna benzer satırlar çıkar:

```
14:02:11 Patients: 28 train / 6 val / 6 test (held out) | device: cuda
14:05:40 epoch   1/2 | loss 0.9312 | val Dice TC 0.041 WT 0.213 ET 0.008 | mean 0.0873 (best 0.0873) | 207s
```

Bu satırı okumak:

- `28 train / 6 val / 6 test`: hastaların nasıl ayrıldığı.
- `device: cuda`: GPU kullanılıyor. `cpu` yazıyorsa dur, Accelerator ayarını düzelt.
- `loss`: kayıp. Epoch'tan epoch'a düşmeli.
- `val Dice TC / WT / ET`: doğrulama hastalarında üç bölgenin örtüşme puanı (0 ile 1 arası, yüksek iyi). 2 epoch'ta düşük olması normal.
- Sondaki `207s`: bu epoch'un süresi. **Bu sayıyı not et.**

**Süre hesabı.** Tam eğitimde hasta sayısı yaklaşık 9 kat fazla, yani bir epoch kabaca `9 × (denemedeki süre)` sürer. Bizim ilk eğitimimizde tam epoch ortalama 6 dakika, 100 epoch toplam 9,7 saat sürdü. Senin süren farklı olabilir; denemede gördüğün sayıya güven. Çok uzun çıkarsa 6. hücrede `--epochs` değerini düşür (örneğin 50). Epoch sayısını bir kez seç ve devam ederken değiştirme.

Deneme hata vermeden bittiyse her şey çalışıyor demektir. Buraya kadar harcanan kota 20 dakika civarıdır.

## 6. Gerçek eğitim: arka planda çalıştırma

Etkileşimli oturumda sekmeyi kapatırsan ya da bir süre dokunmazsan oturum kapanır. Saatlerce sürecek iş için Kaggle'ın **arka planda çalıştırma** özelliğini kullanırız:

1. 5. hücreyi (deneme) artık çalıştırmaya gerek yok. Hücrenin ilk satırının başına `#` koy ya da hücreyi sil.
2. Sağ üstte **Save Version**'a bas.
3. **Version type** olarak **Save & Run All (Commit)** seç.
4. Aynı pencerede gelişmiş ayarlarda GPU'nun seçili olduğunu kontrol et.
5. **Save**'e bas.

Bu andan sonra Kaggle defteri baştan sona, senin tarayıcından bağımsız çalıştırır. Sekmeyi, bilgisayarı kapatabilirsin.

**Takip etmek için:** Sol altta (ya da defter sayfasında) çalışan sürümü görürsün. Üstüne tıklayınca **Logs** sekmesinde epoch satırları akar.

Eğitim 8 saat dolmadan kendiliğinden durur ve buna benzer bir satır yazar:

```
Time budget of 8.00 h reached after epoch 80. Run again with --resume to continue.
```

Bu hata değil; planlanan durma. Sürüm "başarılı" olarak biter ve çıktı dosyaları saklanır.

## 7. Kaldığı yerden devam

Her oturum sıfır bir makinedir; önceki oturumun dosyaları orada yoktur. Onları **girdi olarak** bağlaman gerekir:

1. Defteri tekrar aç (**Edit**).
2. Sağ panelde **Add Input** → sekmelerden **Notebooks**'u (ya da "Your Work") seç → kendi defterini bul ve ekle. Böylece önceki sürümün çıktısı `/kaggle/input/` altında görünür.
3. Tekrar **Save Version → Save & Run All (Commit)**.

Defterin 4. hücresi önceki `last_model.pt`, `best_model.pt`, `split.json` ve `history.json` dosyalarını bulup çalışma klasörüne kopyalar. 6. hücredeki `--resume` sayesinde eğitim kaldığı epoch'tan sürer. Logda buna benzer bir satır görürsün (sayılar örnektir):

```
Resumed from epoch 80 (best val Dice 0.8100)
```

Bunu eğitim `epoch 100/100` satırına ulaşana kadar tekrarla. Her seferinde eklediğin girdi, defterin **en son** sürümünün çıktısı olmalı; Kaggle girdiyi güncellemeni isterse güncelle.

Haftalık kotan biterse beklemen gerekir; kota haftalık yenilenir. Dosyalar kaybolmaz.

## 8. Eğitim bitti: test ölçümü

Bu adımı yalnızca eğitim tamamen bittiğinde yap.

1. Defteri aç, 7. adımdaki gibi son sürümün çıktısını girdi olarak ekle.
2. 6. hücrenin (eğitim) başına `#` koy ki tekrar eğitmesin.
3. 8. hücrede `RUN_TEST = False` satırını `RUN_TEST = True` yap.
4. Bu sefer etkileşimli çalıştırabilirsin (yaklaşık 55 hasta, birkaç dakika): hücre 1, 2, 3, 4, sonra 7 ve 8.

Çıktı şuna benzer:

```
55 test patients
  TC: Dice mean 0.8312 | median 0.8790 | min 0.2104 || HD95 mean 7.41 mm | median 4.12 mm | undefined in 0 case(s)
      volume: mean error ... cm3 | median absolute error ... cm3
  WT: Dice mean 0.8951 | median 0.9120 | min 0.6033 || HD95 mean 5.86 mm | median 3.61 mm | undefined in 0 case(s)
  ET: Dice mean 0.7644 | median 0.8201 | min 0.0000 || HD95 mean 6.02 mm | median 2.83 mm | undefined in 2 case(s)
  Mean Dice: 0.8302 | Mean HD95: 6.43 mm
```

(Bu sayılar yalnızca biçimi göstermek için yazılmış örnektir, gerçek sonuç değildir.)

Bu, modelin hiç görmediği hastalardaki başarısıdır. Dice yüksek iyi (0-1), HD95 düşük iyi (milimetre). `undefined in 2 case(s)`: o bölge 2 hastada yalnızca tahminde ya da yalnızca uzman maskesinde var, o yüzden HD95 hesaplanamadı; bu vakalar ortalamaya katılmaz ama sayılır. Sayıların nasıl okunacağı `docs/MODEL_EGITIMI.md` 8. bölümde anlatılıyor.

5. Defterin son hücresini de çalıştır: test sonuçlarından `MODEL_KARTI.md` (modelin tek sayfalık kimlik kartı) üretilir ve her şey `neurascan_sonuc.zip` dosyasına konur. Kart yalnızca gerçek sonuç dosyalarındaki sayıları kullanır.
6. Sonuçların saklanması için bir kez daha **Save Version** yap (bu sefer **Quick Save** yeterli; çıktıyı da kaydet seçeneğini işaretle).

Test hücresindeki komut `--tta` ve `--min-component-voxels` ayarlarını kullanmaz (ikisi de kapalı). Bunları denemek istersen önce doğrulama hastalarında dene; nedeni `docs/MODEL_EGITIMI.md` 7. bölümde.

## 9. Dosyaları indir

Defterin son hücresi teslim edilecek dosyaları tek bir zip'te toplar: `neurascan_sonuc.zip`. Bu hücreyi 8. adımdan sonra çalıştır (etkileşimli oturumda hücre 1-4, 7, 8 ve son hücre), sonra **Save Version** yap.

Defter sayfasında **Output** sekmesine gir ve `neurascan_sonuc.zip` dosyasını indir. İçinde (hangileri varsa) şunlar bulunur:

- `best_model.pt`: eğitilmiş model. Arayüz bunu kullanacak.
- `eval/test_summary.json` ve `eval/test_per_case.csv`: başarı raporu (Dice, HD95, hacim hatası).
- `history.json`: eğitim eğrisi.
- `split.json`: hangi hasta hangi grupta. **Bunu sakla**; ileride başka bir modelle karşılaştırma yaparken aynı test hastalarını kullanmak için gerekir.
- `MODEL_KARTI.md`: modelin kimlik kartı. Repoda `docs/MODEL_KARTI.md` olarak saklanabilir.

`best_model.pt` dosyasını GitHub'a koyma (büyük dosya, `.gitignore` zaten engelliyor). Bilgisayarında sakla.

## 10. Sık görülen sorunlar

| Belirti | Sebep ve çözüm |
|---|---|
| `no kernel image is available for execution on the device` ya da `P100 ... not compatible with the current PyTorch installation` | Accelerator olarak P100 seçilmiş; Kaggle'daki PyTorch artık bu kartı desteklemiyor. Accelerator'ı **GPU T4 x2** yap, oturum yeniden başlar, hücreleri baştan çalıştır. |
| `CUDA: False` ya da `device: cpu` | Accelerator kapalı. Sağ panelden GPU seç; oturum yeniden başlar, hücreleri baştan çalıştır. |
| Accelerator / Internet seçenekleri yok | Telefon doğrulaması yapılmamış (1. adım). |
| `git clone` ya da `pip install` hata veriyor | Internet kapalı. Sağ panelden aç. |
| `Maske dosyası bulunamadı` | Veri seti eklenmemiş ya da yanlış veri seti (içinde `_seg` dosyası olmayan). 3. adım. |
| `CUDA out of memory` | Kart belleği yetmedi. 6. hücreye `--roi 96 96 96` ekle. Devam eden bir eğitimde değil, yeni başlarken değiştir. |
| Devam ettirdim ama 1. epoch'tan başladı | Önceki sürümün çıktısı girdi olarak eklenmemiş (7. adım). 4. hücrenin çıktısına bak: "Önceki eğitim bulundu" demeli. |
| Sürüm "timeout" ile bitti, çıktı yok | `--max-hours` oturum sınırından büyük kalmış. 8'i 7'ye indir. |
| `Skipping ...: missing modality` uyarıları | Eksik dosyalı hasta atlandı. Birkaç tane olması sorun değil. |
| Zip'te `MODEL_KARTI.md` yok | Test ölçümü (8. adım) yapılmamış: kart yalnızca gerçek test sonuçlarından üretilir. Önce 8. adımı yap. |
| `Model card NOT written: ...` | Sonuç dosyası bozuk ya da içinde gereken bir değer yok. Mesaj hangisi olduğunu söyler. Zip yine oluşur, yalnızca kart içinde olmaz. |
| Kota bitti | Haftalık yenilenmeyi bekle. `last_model.pt` son sürümün çıktısında duruyor, kaybolmaz. |

## 11. Eğitilmiş modeli yeniden ölçme

Defter: `notebooks/kaggle_degerlendirme.ipynb`. **Eğitim yapmaz.** Yayımlanan modeli aynı hasta ayrımıyla ölçer ve iki soruya cevap arar:

1. Ölçtüğümüz hacimler uzman maskesinin hacminden kaç cm³ sapıyor?
2. TTA (dört ayna görüntüsünün ortalaması) bu modelde daha iyi mi?

İkisinin de cevabını henüz bilmiyoruz; defter bunun için var.

1. Defteri 2. bölümdeki gibi içeri al.
2. **Input:** BraTS2020 veri seti ve `best_model.pt`. Model için **Add Input → Upload → New Dataset**; veri setini **Private** bırak.
3. **Accelerator:** GPU T4 x2, **Internet:** açık.
4. Hücreleri sırayla çalıştır. Model dosyası yayımlanan modelin aynısı değilse 3. adımdaki hücre durur; bu bilerek yapılmıştır.
5. 4. adımdaki doğrulama (val) tablosuna bak ve TTA kararını **orada** ver. Test sonucuna bakıp karar verme.
6. Sonra `RUN_TEST = True` yapıp test hücresini çalıştır. "normal" satırları yayımlanan sonuca çok yakın çıkmalı.
7. **Output** sekmesinden `neurascan_degerlendirme.zip` dosyasını indir. İçinde yalnızca sonuç dosyaları vardır, hasta görüntüsü yoktur.

Takıldığın yerde hücrenin çıktısını (özellikle son 20-30 satırı) kopyalayıp bana at; oradan devam ederiz.

## 12. v3 modelini eğitmek

Defter: `notebooks/kaggle_egitim_v3.ipynb`. Eskisinden farkı: hücrelere tek tek dokunmazsın. Aynı işlemi iki kez yaparsın; eğitim, ölçüm ve zip kendiliğinden olur. Neyin neden değiştiği `docs/MODEL_EGITIMI.md` 11. bölümde.

**Birinci oturum**
1. Defteri içeri al (2. bölüm). Kodun `main` dalında olması gerekir; defter kodu oradan çeker.
2. **Input:** `awsaf49/brats20-dataset-training-validation`. İstersen eski `best_model.pt` dosyanı da **Private** veri seti olarak ekle; o zaman eski ve yeni modelin hacim hataları da karşılaştırılır.
3. **Accelerator:** GPU T4 x2 (bu defter iki kartı da kullanır). **Internet:** açık.
4. **Save Version → Save & Run All (Commit)**. Sekmeyi kapatabilirsin.
5. Loglarda 3. epoch'tan sonra `Planned: ... epochs` satırını görürsün: ölçülen hıza göre kaç epoch yapılacağı. Oturum en geç 8,5 saatte kendiliğinden biter ve son satırda `DEVAM GEREKİYOR` yazar. Bu hata değildir.

**İkinci oturum**
1. Defteri aç, **Add Input** ile biten sürümün çıktısını ekle (7. bölümdeki gibi).
2. Yine **Save & Run All**. 5. hücre `Önceki oturum bulundu` demeli.
3. Eğitim bitince ölçümler başlar. Sonda `BİTTİ` yazarsa **Output**'tan `neurascan_v3_sonuc.zip` dosyasını indir. Yine `DEVAM GEREKİYOR` derse son sürümün çıktısıyla bir kez daha çalıştır; biten adımlar tekrarlanmaz.

İki oturum toplam yaklaşık 17 saat GPU kotası ister. Tek oturum ayırabiliyorsan **ilk** çalıştırmadan önce `SESSIONS = 1` yap; plan bir kez yapılır, sonradan değiştirmek etkisizdir.

**Zip'te neye bakmalı?**

| Dosya | Ne söyler |
|---|---|
| `eval/test_paired.json` | Aynı 55 hastada yeni - eski ve %95 aralık. **Asıl cevap budur.** Aralık 0'ı içeriyorsa fark gösterilememiştir. |
| `eval/test_summary.json` | Ortalamalar; `groups` içinde ET'si olmayan ve küçük olan hastalar ayrı |
| `eval/test_missing_table.json` | Eksik sekansla sonuçlar (15 kombinasyon) |
| `postprocess_val.json` | Temizlik sınırlarının doğrulama hastalarında nasıl seçildiği |
| `MODEL_KARTI.md`, `eval/model.json` | Modelin kimliği |

Sonuç kötü çıkarsa ayarı değiştirip aynı 55 hastada yeniden ölçme: test hastaları o zaman ayar hastasına döner. Doğrulama sonucuna bak.

| Belirti | Çözüm |
|---|---|
| `Bu deneme durdu`, ardından yeni `===` satırı | Sorun değil: daha küçük bir ayarla sürdürüyor. Üç deneme de durduysa ilk hatanın son 30 satırını bana at. |
| `Önceki oturum yok` (ikinci oturumda) | Önceki sürümün çıktısı eklenmemiş. |
| `başka bir hasta ayrımı kullanmış` | Yanlış defterin çıktısı eklenmiş. |
| `Yarım kalan adımlar` | Çıktıyı Input ekleyip yeniden çalıştır; yalnızca o adımlar yapılır. |

## 13. Dış doğrulama

Defter: `notebooks/kaggle_dis_dogrulama.ipynb`. Yeni model bittikten sonra çalıştır.

1. Veriyi yüklemen gerekmez: defter, BraTS 2021 kimliği olmayan 202 hastayı açık kopyadan (Hugging Face `MedOtter/UCSF-PDGM`, CC BY 4.0) kendisi indirir. Eski modelin ölçüldüğü sürümün aynısıdır ve her dosyanın özeti denetlenir. Kendi UCSF-PDGM kopyanı kullanmak istersen metadata CSV ile birlikte **Input** olarak ekle; o zaman indirme yapılmaz.
2. **Input:** v3 defterinin **biten** sürümünün çıktısı, istersen eski `best_model.pt`.
3. **GPU T4 x2**, Internet açık, **Save & Run All**.
4. Son satır `DEVAM GEREKİYOR` derse bu sürümün çıktısını ekleyip yeniden çalıştır.

Hücre `DURDU: ...` diye biterse veri beklenen düzende değildir. Tahmin edip geçmez; mesajı bana at. Ana grup ve ana ölçüt önceden sabittir (`docs/MODEL_EGITIMI.md` 12. bölüm); sonucu gördükten sonra değiştirme.
