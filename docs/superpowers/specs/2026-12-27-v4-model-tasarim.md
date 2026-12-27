# v4 modeli: tek etiket tanımı, evre 2-3 verisi

Yazılış: 27 Aralık 2026, yeni veri indirilmeden önce. Arda'nın kararı: **BraTS 2021 etiket tanımı**.
Gerekçe: [UCSF kaybının ayrıştırılması](2026-12-27-ucsf-etiket-ayristirma.md).

## Hedef
Düzeltilecek gerçek hata: evre 2-3 tümörlerde ET. v3 orada ET'si olmayan 75 hastanın 39'unda ET uydurdu, olan 24 hastanın 7'sinde ET'yi kaçırdı.

## Etiket tanımı
1 = nekroz, 2 = ödem ve kontrast tutmayan / infiltre tümör, 4 = kontrast tutan. (BraTS 2023 dosyalarında 4 yerine 3 yazar; kod ikisini de okur.)
BraTS 2020 maskeleri **hiç kullanılmaz**. Aynı hastaların 2021 tanımıyla yeniden çizilmiş hali BraTS 2023 GLI içindedir. Böylece çelişkili etiket karışmaz.

## Veri
| Set | Ne için | Not |
|---|---|---|
| BraTS 2023 GLI (1.251 çekim, 1.133 hasta, CC BY 4.0) | eğitim, doğrulama, kendi test | çoğu evre 4 |
| UTSW-Glioma (625 hasta, evre 2-4, CC BY 4.0) | eğitim, doğrulama, ayrı test | evre 2-3'ün asıl kaynağı |
| UCSF-PDGM, 202 hasta | **yalnızca son test** | eğitimde ve ayarda yok |

### Bir veri setinin eğitime girme şartları
Tutmayan set girmez, sebebi yazılır:
1. Yalnızca 0, 1, 2 ve 3/4 etiketleri var; dört sekans aynı ızgarada, 1 mm, kafatası ayıklanmış.
2. Etiket 3/4, T1c'de 1 ve 2'den parlak (hastaların en az %70'inde, `external.py`'deki kural).
3. **Tanım denetimi:** ET'si boş hastaların çoğunda etiket 1 de boş olmalı. Kontrast tutmayan tümör 1'e yazılmışsa set 2020 tanımındadır ve olduğu gibi katılmaz.
4. UTSW makalesi yarı otomatik maskelerin yalnızca bir bölümünün elle düzeltildiğini yazıyor (362). Hangilerinin düzeltildiği dosyada varsa test yalnızca onlardan seçilir.

### Sızıntı
- UCSF kaynaklı **bütün** BraTS 2023 hastaları eğitimden çıkar (UCSF tablosundaki `BraTS21 ID`). 202 hasta zaten o listede yok; ama aynı hastanenin öbür hastalarıyla eğitilirse "başka hastane" testi olmaktan çıkar.
- Bugünkü 55 test hastamızın BraTS 2023'teki karşılığı eğitim ve doğrulamadan çıkar. Eşleme resmî tablodan yapılır, görüntü benzerliğiyle denetlenir (tablo bulunamadı, bkz. Ek 1). Eşlenemeyen hasta kalırsa eğitim başlamaz.
- Ayrım hastaya göredir; bir hastanın bütün çekimleri aynı gruptadır.
- UTSW: %65 eğitim, %10 doğrulama, %25 test; kimliğin SHA-256'sına göre, evre içinde.

## Yöntem
**v3 tarifi değişmeden kalır** (SegResNet 32 filtre, dice_ce, sekans düşürme, EMA), sıfırdan eğitilir. Bu turda değişen iki şey etiket tanımı ve veridir; ikisi birlikte değiştiği için etkileri ayrı ayrı söylenemez. Mimari ve kayıp denemesi bu sonuçtan sonraya kalır.
ET eşiği yalnızca doğrulama hastalarında, `tune.py`'nin bugünkü kuralıyla seçilir. Bu kez doğrulamada ET'si boş çok daha fazla hasta olacaktır.

## Başarı ölçütü
Üç test grubu birer kez açılır; v3 de aynı hastalarda, aynı 2021 maskeleriyle ölçülür. Farklar hasta hasta, bootstrap %95 aralıkla.

v4 yayımlanır, eğer **hepsi** tutarsa:
1. **Ana ölçüt:** UCSF evre 2-3 grubunda (99 hasta) ET Dice farkının aralığı bütünüyle 0'ın üstünde.
2. ET'si dolu 24 hastada tamamen kaçırılan sayısı v3'ten (7) fazla değil. Yoksa kazanç "hiç ET çizmemekten" gelmiş olabilir.
3. UCSF evre 4 grubunda (103 hasta) ortak skor (WT+ET)/2 farkının alt sınırı −0,01'in üstünde.
4. Kendi 55 test hastamızda ortak skor farkının alt sınırı −0,02'nin üstünde.

TC ve üç bölgeli ortalama (v3: 0,690) da yazılır, ama artışı **başarı sayılmaz**: v3 başka tanımla eğitildiği için TC'deki artışın çoğu tanımdan gelecektir. Bu cümle sonuçla birlikte her yerde yazılır.
UCSF'nin ayrıntılı sonuçlarına bakarak bu planı yaptık; UCSF'teki kazanç bu yüzden hafifçe iyimser olabilir. Bundan etkilenmeyen ölçüm UTSW testidir.

## Ek 1: BraTS 2023 denetiminin sonucu (28 Aralık 2026, eğitimden önce)
Yukarıdaki kurallar maskeler açılmadan yazıldı. Maskeler açılınca **3. şart set bütününde tutmadı**: ET'si boş 33 çekimin yalnızca 6'sında etiket 1 boş. TCIA'nın kaynak tablosuna göre bakınca iki tanımın karışık olduğu görüldü:

| Kaynak | Çekim | ET'si boş | Bunlarda etiket 1 de boş | Karar |
|---|---|---|---|---|
| TCGA-LGG | 65 | 20 | 0 | eski tanım, eğitime girmez |
| Collection 4 | 30 | 7 | 0 | eski tanım, eğitime girmez |
| UCSF-PDGM | 381 (+1 ek) | 4 | 4 | tanım uygun; başka sebeple (dış test) zaten dışarıda |
| UPENN-GBM ek, Collection 5 | 155 | 2 | 2 | uygun |
| Öbür kaynaklar | 619 | 0 | - | bu denetim bir şey söyleyemez, girer |

**Değişen kural:** 3. şart setin bütününe değil, setin içindeki her kaynağa ayrı uygulanır (`src/brats/label_audit.py`). Tek değişiklik budur ve eğitimi yalnızca daraltır. Öbür şartlar tuttu: etiketler 0/1/2/3, bütün çekimler 240x240x155 ve 1 mm; ET, T1c'de 1.215 çekimin 1.214'ünde öbür tümör bölgelerinden parlak.

Sonuçları:
- BraTS 2023'ten eğitime neredeyse yalnızca evre 4 kalır. Evre 2-3'ün kaynağı UTSW'dir; UTSW denetimden geçmezse bu plan durur ve yeniden konuşulur.
- Kendi 55 test hastamızın LGG olanlarında 2021 maskeleri de eski tanımlı olabilir. Orada zaten yalnızca ortak skor (WT+ET)/2 ölçülüyor; TC yorumlanmaz.
- UCSF hastaları iki tablonun birleşimiyle ayıklanır: BraTS kaynak tablosunda UCSF'nin kendi tablosunda olmayan 2 hasta daha var (00051 ve 01610).
- BraTS 2020 ile 2021 numaraları arasında yayımlanmış tablo bulamadık. 55 hasta görüntüden tanınır (`src/brats/same_scan.py`): aynı çekimin voksel korelasyonu en az 0,95, en yakın yabancınınki 0,80'in altında olmalı. Yöntem, programdaki örnek hastada (MSD `BRATS_306`) sınandı: 1,00 ve 0,37.
