# Hazırlık hattı: hastane DICOM'undan modele

Model yalnızca hazır görüntü tanır: kafatası çıkarılmış, dört dizisi üst üste oturan, 1 mm aralıklı hacimler.
`src/prep/` hastaneden gelen ham diziyi bu hale getirir. Bu belge ne yaptığını, neyi ölçtüğümüzü ve neyi
**ölçmediğimizi** anlatır. Araştırma amaçlıdır; klinik doğrulaması yoktur.

## Adımlar

1. **Okuma** (`dicom.py`). Klasör ya da ZIP. Dosyalar güvenilmez sayılır: ZIP içindeki adlar hiç kullanılmaz; boyut, adet,
   sıkıştırma oranı ve şifre denetlenir. Eğik çekim, çok kareli dosya, yinelenen dosya, eşit olmayan aralık desteklenir.
   Az sayıda eksik kesit komşularından doldurulur ve uyarı verilir; %10'dan fazlası ya da art arda ikiden fazlası eksikse seri reddedilir.
   Bir seride birden çok hacim varsa ayrılır; ötekine göre %10'dan fazla kesiti eksik olan parça **yarım** sayılır ve reddedilir. Kesit numaraları
   atlıyorsa uyarı verilir. Sondan kesilmiş tek bir seri dosyalardan anlaşılamaz; onun için 5. adımdaki kapsam uyarısı vardır.
2. **Dizileri tanıma** (`series.py`). FLAIR, T1, kontrastlı T1 ve T2'yi seri adından ve çekim değerlerinden **tahmin eder**.
   Son sözü kullanıcı söylemelidir. Birden çok hasta ya da tarih karışmışsa durur.
3. **Beyni ayırma** (`skullstrip.py`). MindGrab ağı, 585 KB, MIT lisanslı ([ayrıntı](../src/prep/weights/README.md)).
4. **Hizalama** (`register.py`). Diziler kontrastlı T1'in üzerine döndürülüp kaydırılır (esnetme yok). Sonuç ölçülür;
   güvenilmezse o dizi **kullanılmaz** ve `registration_failed` uyarısı verilir.
5. **Yazma** (`pipeline.py`). 1 mm ızgara, tek örnekleme, beyin dışı tam sıfır. `to_native` maskeyi özgün çekime geri taşır.
   `partial_coverage` uyarısı: bir dizi beynin %97'sinden azını gösteriyorsa ya da referansın kenar kesitinde 15 cm²'den çok beyin varsa (dokuz gerçek
   hastanın referansında 0; bir hastanın kontrastlı T1'i alttan ve üstten kesildiğinde 55 ve 179 cm²).

BraTS biçiminde gelen hazır görüntülere dokunulmaz.

## Ölçümler

Veri: IDC'den UPENN-GBM (6 hasta) ve ReMIND (3 hasta), ikisi de CC BY 4.0. UPENN'in "Processed" serilerinde yüz silinmiş ama
**kafatası duruyor**; kesitler özgün geometride. Yani gerçek bir sınama. Süreler başka işlerle paylaşılan CPU'da, 2 iş parçacığıyla ölçüldü.

### Beyni ayırma

Bağımsız bir programla (SynthStrip) karşılaştırdık. SynthStrip kesin doğru değildir; bu sayı yalnızca **iki programın uyuşmasıdır**.

| Hasta | Dizi | Dice (bizimki–SynthStrip) | Hacim, cm³ (bizimki / SynthStrip) |
|---|---|---|---|
| UPENN-004 | kontrastlı T1 | 0,978 | 1535 / 1541 |
| UPENN-100 | kontrastlı T1 | 0,975 | 1841 / 1844 |
| UPENN-158 | kontrastlı T1 | 0,972 | 1638 / 1605 |
| UPENN-351 | kontrastlı T1 | 0,975 | 1619 / 1587 |
| UPENN-576 | kontrastlı T1 | 0,974 | 1746 / 1714 |
| UPENN-494 (5 mm) | kontrastlı T1 / T1 / T2 / FLAIR | 0,969 / 0,969 / 0,977 / 0,969 | 1733–1774 / 1768–1790 |
| ReMIND-058 | kontrastlı T1 | 0,975 | 1488 / 1509 |
| ReMIND-111 | kontrastlı T1 | 0,974 | 1482 / 1464 |

- Cerrahın çizdiği tümörün maske içinde kalan payı: ReMIND-058 %99,8, ReMIND-111 %100, ReMIND-001 %95,3.
- ReMIND-001'de referans beynin %99,9'u maskemizin içinde. ReMIND-058'in beyin referansı açıldığında kesitleri karışık çıktı
  (iki program da %78 veriyor, gözle maske doğru); bu yüzden sayılmadı. Karışıklık dosyada mı, bizim okuyucumuzda mı, bilmiyoruz.
- Süre: 55–138 sn (bilgisayar doluyken uzuyor). SynthStrip daha hızlı (18–38 sn), ama ağırlığı 30,8 MB (sınırımız 10 MB) ve dağıtım iznini doğrulayamadık.
  HD-BET'in ağırlığı bu ortamda indirilemedi, denenmedi.

### Hizalama

| Sınama | Sonuç |
|---|---|
| Aynı hastanın dizileri (27 çift) | 27'si kabul edildi |
| Yanlış hastanın dizisi (45 çift) | 45'i reddedildi |
| Bilinen hareketi geri bulma (20 deneme, 6–30°, 7–45 mm) | 18'i kabul edildi: hata 17'sinde en çok 0,7 mm, birinde 1,7 mm. 2'si reddedildi |

- Kenar uyumu doğru çiftlerde en az 0,296, yanlışlarda en çok 0,187 (eşik 0,25). Keskinlik doğruda en az 0,153, yanlışta en çok 0,071
  (eşik 0,12). Eşikler **aynı hastaların çoğuna bakılarak** seçildi; bağımsız bir sınama değildir. En yakın doğru çift ReMIND-001 FLAIR; pay dar.
- Reddedilen iki deneme gürültülü bir hastada (351) 20° ve 30° dönmeydi. Hatalı sonuç sessizce kabul edilmedi.
- Gerçek örnek: UPENN-158 iki T1 arasında başını 11,6° çevirmiş; hizalama bunu düzeltti.
- Süre: dizi başına ortanca 8 sn; reddedilecek çiftte 47 sn (daha çok başlangıç denenir).

### Atlasa çevirmek gerekiyor mu?

Hayır. MSD Task01'den 5 hastayı döndürüp kaydırdık, modelin Dice'ı nasıl değişiyor diye baktık. Bu veri eğitimle örtüşür:
**yalnızca farklar** anlamlıdır, başarı ölçüsü değildir.

| Değişiklik | Ortalama fark (tüm tümör) | Tek hastada en kötü / en iyi |
|---|---|---|
| Kaydırma 20/15/10 mm | −0,001 | −0,002 / 0,000 |
| Öne eğme +10° / −10° | +0,007 / −0,005 | −0,026 / +0,034 |
| Öne eğme +20° | +0,019 | −0,028 / +0,115 |
| Yana dönme 10° | +0,025 | −0,001 / +0,117 |
| Yana yatma 10° | −0,006 | −0,032 / +0,002 |
| Yarım voksel yumuşama | −0,016 | −0,078 / +0,004 |

Büyük oynamaların hepsi tek hastadan (S_186); model orada zaten kararsız (başlangıç 0,66). Beş hasta azdır.

### Uçtan uca: ham DICOM → hazırlık → v2 modeli

Dokuz hastanın hepsi (ön + kontrastlı T1, T2, FLAIR) baştan sona işlendi. Hazırlık 72–203 sn, model 33–67 sn sürdü.

| Hasta | Referans | Tüm tümör | Çekirdek | Kontrast tutan |
|---|---|---|---|---|
| UPENN-494 | **radyolog düzeltmesi** | 0,903 | 0,831 | 0,821 |
| UPENN-351 | başka bir yapay zekâ | 0,924 | 0,944 | 0,910 |
| UPENN-576 | başka bir yapay zekâ | 0,901 | 0,917 | 0,868 |
| UPENN-100 | başka bir yapay zekâ | 0,903 | 0,689 | 0,647 |
| UPENN-158 | başka bir yapay zekâ | 0,745 | 0,414 | 0,538 |
| UPENN-004 | başka bir yapay zekâ | 0,694 | 0,425 | 0,520 |
| ReMIND-111 | cerrahın tümör çizimi | 0,741 | – | – |
| ReMIND-058 | cerrahın tümör çizimi | 0,681 | – | – |
| ReMIND-001 | cerrahın tümör çizimi | 0,527 | – | – |

**Bu tablo bağımsız başarı ölçüsü değildir.** UPENN hastalarının bir kısmı BraTS'ta, dolayısıyla modelin eğitiminde olabilir.
"Başka bir yapay zekâ" (AIMI) kesin doğru değildir. ReMIND çizimi ödemi ayrı saymaz; model sayar.

Kaplamalara gözle baktık: beyin kesimi ve hizalama düzgün. Düşük sayılarda gördüğümüz, modelin kendi hataları:
004'te genişlemiş karıncığı ölü doku sanıyor, 158'de kanamalı boşluğu çekirdeğe katmıyor, 001'de anten yakınındaki
parlaklığı ödem sayıyor (parlaklık farkı özgün dosyada var; hazırlık düzeltmiyor).

## Gizlilik

Ad, doğum tarihi ve hasta numarası yazılmaz; numara yalnızca "aynı hasta mı" diye bellekte karşılaştırılır. İki dikkat noktası:
`native_reference.nii.gz` özgün çekimdir ve **yüzü içerir**; seri açıklaması serbest metindir, hastane oraya ad yazmış olabilir.

Sunucuda ikisi de vakaya **girmez**. Ham dosyalar `data/cases/.ithalat-*` adlı geçici klasörde durur; özgün dosya adları diske
yazılmaz, seri açıklamaları yalnızca bellekte tutulup ekranda gösterilir. Klasör şu durumlarda silinir: hazırlık bitince ya da
başarısız olunca, kullanıcı vazgeçince, onaylanmadan 60 dakika geçince, dörtten fazla açık yükleme olunca (en eskisi), program
kapanınca; çökmüşse sonraki açılışta. Çökmeden sonra program açılmazsa klasör diskte kalır. Silme sıradan dosya silmedir, diskin
üzerine yazılmaz. Onaylanan yükleme hazırlanana kadar durur; 60 dakika sınırı ona uygulanmaz.

Vakada kalan: hazırlanmış dört görüntü (beyin dışı sıfır), maske ve `case.json`. `tests/test_imports.py` içindeki bir test, dosyalara konan
sahte ad, tarih, kurum ve numaraları saklanan her baytta (sıkıştırılmışlar açılarak) arar.

## Bilinen sınırlar

- Denenen çekimler araştırma arşivlerinden. Gerçek bir Türk hastanesinin dışa aktarımı, gerçek "enhanced" DICOM, çocuk hasta ve
  ameliyat sonrası boşluk **denenmedi**. Çok kareli ve bozuk dosyalar yalnızca yapay örneklerle sınandı.
- Windows'ta çalıştırılmadı.
- Dört diziden biri eksikse ya da hizalanamazsa model çalıştırılmamalıdır; hazırlık eksik diziyi uydurmaz.
- Kalın kesitte 1 mm ızgaraya yazmak ayrıntı kazandırmaz; `thick_slices` uyarısı bunun içindir.
