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

## Ek 2: UTSW-Glioma denetiminin sonucu (28 Aralık 2026, eğitimden önce)
625 hastanın tamamı indi; hiçbiri BraTS 2023'te yok (en yüksek benzerlik 0,62). Aşağıdaki kararlar **maskeler görüldükten sonra, eğitimden önce** verildi.

**Elle düzeltilmemiş 263 maske eğitime girmez.** Bunlar otomatik (FeTS) maskelerdir ve eski tanımdadır: ET'si boş 61 hastanın yalnızca 8'inde etiket 1 de boş (3. şart tutmuyor).

**Elle düzeltilmiş 362 maske girer**, ama içindeki kodları veri seti açıklamıyor. Bulduğumuz (`src/brats/utsw_masks.py`):

| Durum | Hasta | Ne yapıldı |
|---|---|---|
| 1 nekroz, 2 ödem + kontrast tutmayan tümör, 4 ET | 231 | olduğu gibi |
| 1 ve 2 yok, ET dışındaki her yer 3 (T1c'de koyu) | 32 | 3, 2 yapıldı |
| Etiketler ara değerlemeyle bozulmuş | 99 | onarıldı |

Son satır: maske başka bir ızgaraya taşınırken etiketler parlaklık gibi ortalanmış. 0 ile 2'nin ortası 1 ("nekroz"), 2 ile 4'ün ortası 3 çıkıyor. İzi, bütün tümörü saran 1-2 voksellik bir 1 kabuğudur: tümör yüzeyinin sağlam maskelerde en çok 0,06'sı, bozuklarda en az 0,47'si kod 1; arada hasta yok. Düzeltilmeden eğitilseydi model her tümörün çevresine nekroz çizmeyi öğrenirdi.

Onarım: güvenilmeyen voksel (ince film ya da yüzeye 2 vokselden yakın 1), çevresindeki güvenilir etiketlerden en çok oyu alana gider. Sınandı:
- 40 sağlam maske aynı yolla bozulup onarıldı; aslına göre Dice WT 0,98, TC 0,97, ET 0,95. Onarılmadan TC 0,85 idi.
- Gerçek bozuk maskelerin ET'li 82'sinde bağımsız FeTS maskesiyle TC uyumu 0,60'tan 0,79'a çıktı. ET'si boş 15'inin hepsinde sahte nekroz tamamen silindi.
- Onarım kusursuz değildir; bu yüzden **onarılan 99 hasta test edilmez**, yalnızca eğitim ve doğrulamaya girer.

**Şartlar** (`utsw_audit.json`): etiketler uygun; ET, T1c'de denetlenen sağlam maskelerin biri dışında hepsinde en parlak; ET'si boş 92 hastanın 73'ünde etiket 1 boş (%79). Onarılanlar sayılmasa 77'de 58 (%75), yani geçişi onarım sağlamıyor.

**Ayrım:** 896 eğitim, 107 doğrulama, 145 test (55 eski hastamız + 90 UTSW). Evre 2-3: 81 eğitim, 12 doğrulama, 31 UTSW testi. UCSF 202 hasta ayrıca dış testtir.

**Tarife tek ek:** v3'ün verisinde hastaların yaklaşık %21'i düşük dereceliydi (76/369); burada bu pay %9'a düşerdi ve model onları v3'ten seyrek görürdü. Bu yüzden evre 2-3 eğitim hastaları her epoch'ta 3 kez, her seferinde başka bir parçayla gösterilir (pay %23). Kat sayısı v3'ün payından hesaplandı, sonuç görerek seçilmedi. Geri kalan tarif v3'tür.

Test defteri eğitim bitmeden yazıldı ve sahte hastalarda denendi: `notebooks/kaggle_v4_test.ipynb`. v3'ün UCSF sonucu depodaki hasta tablosundan okunur; kendi 55 hastamızda ve UTSW'de iki model aynı oturumda ölçülür.
