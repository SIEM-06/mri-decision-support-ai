# Değişim haritası: ne yapar, ne kadar doğru, nerede susar

Kod: `src/change/`. Aynı hastanın iki çekimi verilir; program tümörün **nerede** büyüdüğünü, küçüldüğünü ya da aynı kaldığını
yeni çekimin üzerinde gösterir. Tahmin yapmaz, büyüme hızı ya da yanıt kategorisi (RANO) üretmez.

```python
from src.change.change import Study, change_map
sonuc = change_map(Study("eski_t1ce.nii.gz", "eski_maske.nii.gz"), Study("yeni_t1ce.nii.gz", "yeni_maske.nii.gz"), "cikti")
```

## Nasıl çalışır
1. **Hizalama.** Kafa iki çekimde aynı yerde durmaz. Eski görüntü döndürülüp kaydırılarak (3 açı, 3 kayma) yeninin üstüne
   oturtulur. Ölçüt karşılıklı bilgidir: iki görüntünün parlaklığı farklı olsa da çalışır. İki tarihin tümörü de hesaba katılmaz.
2. **Hizalama denetimi.** Beynin içindeki belirgin kenarların (kıvrımlar, karıncıklar) iki görüntüde aynı yönde olup olmadığına bakılır:
   1 tam uyum, 0 ilgisiz görüntü. Değer 0,38'in altındaysa **harita çıkarılmaz**, sebebi söylenir.
3. **Maskeyi taşıma.** Eski maske yeni ızgaraya, hacmi korunarak taşınır. Eski hacim olarak her zaman özgün ölçüm verilir.
4. **Karşılaştırma.** `change.nii.gz` (tüm tümör) ve `change_et.nii.gz` (kontrast tutan): 0 yok, 1 kalan, 2 yeni, 3 kaybolan.
   Yan yana bakmak için eski görüntünün hizalanmış hali de yazılır: `earlier_aligned.nii.gz`.

Çekimlerin saklanış yönü, voksel boyu ve ızgarası farklı olabilir. Beyin maskesi yoksa ve kafatası duruyorsa bütün baş kullanılır,
uyarı verilir.

## Ölçülen sonuçlar
Veri: MSD Task01 (kafatası çıkarılmış, 1 mm, uzman maskeli) ve UPENN-GBM (IDC, CC BY 4.0) içinden iki tarihli **12 gerçek hasta**.
Gerçek hastaların görüntüleri hazırlık hattıyla, tümör maskeleri v2 modeliyle hazırlandı. Ölçüm tarihi 2026-12-24.

### Hizalama hatası
| Deneme | Sonuç |
|---|---|
| MSD, bilinen hareket (3-25° ve 3-25 mm), gürültü, düzensiz ışık, farklı parlaklık; 9 hasta | beyin içinde ortalama hata 0,06-0,41 mm; en kötü nokta 0,66 mm |
| Gerçek hastalar, aynı iki tarih bir kez T1ce, bir kez FLAIR ile hizalandı; 11 hasta | iki sonuç arasında ortalama 0,83 mm fark (0,28-1,79 mm) |
| Süre (240×240×155, okuma ve yazma dahil) | 20-24 sn |

Gerçek hastada doğru cevap bilinmez; ikinci satır doğruluk değil **tutarlılık** ölçüsüdür. Gerçekçi beklenti yaklaşık 1 mm'dir.
Aynı girdi iki kez verildiğinde sonuç birebir aynıdır; bunun için hizalama tek iş parçacığıyla yapılır.

**Tümörü dışarıda bırakmak işe yarıyor mu?** Yapay büyümede fark çıkmadı (7 hasta, 14 deneme: 0,16 mm ve 0,17 mm). Ama 60 mm'lik kisti
ameliyatla boşaltılmış gerçek bir hastada, tümör dışarıda bırakılmadığında hizalama yanlış yere oturdu (uyum 0,02); bırakıldığında doğru
oturdu (0,42). Bu yüzden iki tarihin tümörü de dışarıda.

### Yanlış hastayı ayırma
| Çiftler | Sayı | Uyum değeri |
|---|---|---|
| Aynı hasta, iki tarih, T1ce (gerçek) | 12 | 0,42-0,87 |
| Aynı hasta, iki tarih, FLAIR (gerçek, 3 mm kesit) | 11 | 0,37-0,75 |
| Farklı hasta, T1ce (gerçek) | 72 | en çok 0,22 |
| Farklı hasta, FLAIR (gerçek) | 22 | en çok 0,19 |
| Farklı hasta, MSD (T1, T1ce, T2, FLAIR) | 24 | en çok 0,27 |
| Doğru hasta ama sağ-sol ters çevrilmiş (MSD) | 6 | 0,23-0,34 |

- 0,38 sınırı 118 yanlış hasta çiftinin ve 6 ters görüntünün **hepsini** reddetti; 23 gerçek çiftin 22'sini kabul etti. Reddedilen, kisti
  boşaltılmış hastanın FLAIR çiftiydi. Sınır bu verilere bakılarak seçildi, ayrı bir veride sınanmadı. Ters görüntüyle en zor gerçek
  çift arasındaki pay dardır.
- Gerçek çiftlerde hizalama bilerek bozuldu: 5 mm kaydırılmış harita **hiçbir** hastada geçmedi, 3 mm kaydırılmış harita hastaların
  yaklaşık yarısında geçti. Yani kabul edilen bir harita birkaç milimetre kaymış olabilir; uyum 0,50'nin altındaysa bu ekranda söylenir.
- **Aynı tür görüntü kullanılmalı.** Eskisi T2 ya da FLAIR, yenisi T1ce olunca uyum 0,17-0,57'ye düştü; bir hastada hizalama 8 mm yanlıştı
  (ve reddedildi). En iyi seçim iki tarihte de T1ce'dir.
- **Kafatası duran görüntü.** Beyin maskesi verilmeden, bütün baş üzerinden hizalanan 6 gerçek hastada uyum 0,50-0,78, yanlış hastada en çok 0,25
  oldu; sonuç beyin üzerinden yapılandan 5 hastada en çok 0,4 mm, kisti boşaltılmış hastada 1,8 mm farklıydı.
- **Yarım çekim.** Beynin %25, %40 ya da %60'ı kesildiğinde 12 denemenin 11'inde hizalama doğru kaldı (hata en çok 1 mm). Birinde tamamen
  yanlış oldu ve reddedildi (uyum 0). Tümörün diğer çekimde görünmeyen kısmı büyüme sayılmaz, ayrıca bildirilir; bu kısım
  tümörün dörtte birinden fazlaysa harita çıkarılmaz.

### Maskeyi taşımak hacmi bozmasın
Maskeyi başka ızgaraya taşımanın hacme etkisi (25 hasta; aynı maske, üç ayrı ızgara):

| Yöntem | Kontrast tutan bölge, 1 mm ızgara (%5-%95 aralığı) | En kötü durum (bütün bölge ve ızgaralar) |
|---|---|---|
| Doğrusal, 0,5 eşiği | %-6,0 ile %+0,2 | %-16,5 (ince kenarlar siliniyor) |
| En yakın komşu | %-0,2 ile %+0,4 | %-10,6 (ayrıca pürüzlü yüzey yalancı değişim üretiyor) |
| **Seçilen: hacmi koruyan eşik** | %0 | %+0,2 |

Bu sayede `önceki + büyüyen - küçülen = yeni` eşitliği tutar (görüş alanı dışında kalan kısım hariç).

### Değişmeyen tümörde ne kadar "değişim" çıkıyor?
Bu, haritanın en önemli sınırıdır. Yalancı değişim, tümör yüzeyine yayılmış bir kabuğun kalınlığı olarak ölçüldü (17 hasta):

| Kaynak | Tüm tümör | Çekirdek | Kontrast tutan |
|---|---|---|---|
| Aynı maske, taşıma ve hizalama kusursuz | en çok 0,04 mm | 0,05 mm | 0,07 mm |
| Aynı maske, hizalama 1 mm yanlış | en çok 0,20 mm | 0,19 mm | 0,20 mm |
| Aynı maske, hizalama 2 mm yanlış | en çok 0,35 mm | 0,35 mm | 0,34 mm |
| **Güncel (v4.2) model aynı başı ikinci kez işaretlerse**, ortanca | 0,39 mm | 0,23 mm | 0,17 mm |
| 1 mm sınırını aşan hasta sayısı (v4.2) | 17'de 2 | 17'de 1 | 17'de 0 |
| Önceki (v3) model, ortanca | 0,27 mm | 0,13 mm | 0,14 mm |
| 1 mm sınırını aşan hasta sayısı (v3) | 17'de 1 | 17'de 1 | 16'da 0 |
| Eski (v2) model, ortanca | 0,42 mm | 0,41 mm | 0,23 mm |
| 1 mm sınırını aşan hasta sayısı (v2) | 17'de 4 | 17'de 5 | 17'de 4 |

İkinci çekim yapaydır: baş döndürülür, parlaklık, ışık ve gürültü değiştirilir. Asıl belirsizlik hizalamadan değil **modelden** geliyor.
v2 modeli hastaların yaklaşık dörtte birinde ikinci seferde yalnızca kenarı değil, belirgin biçimde farklı bir bölgeyi işaretliyordu (en kötüsü:
94 cm³ yerine 189 cm³). v3 modelinde bu sayı 17 hastada 2, güncel v4.2 modelinde 3'tür (en kötüsü: 26 cm³ yerine 46 cm³). v4.2 bu denemede v3'ten biraz daha az
kararlıdır. Var olmayan yeni bir odak v3'te 2, v4.2'de 1 hastada çıktı. Hiçbir makul kenar sınırı bunu örtmez.
v3'te bir hastada iki seferde de kontrast tutan bölge çizilmedi; o sütunda bu yüzden 16 hasta var. Hasta başına değerler: `results/segresnet_v42/same_head_twice.json`.

Buna göre:
- `boundary_uncertainty_cm3` = tümör yüzeyi × 1 mm (voksel daha kalınsa o yönde voksel kadar). Yalnızca kenarın oynadığı bütün denemeleri kapsar.
  Büyüyen ve küçülen kısmın ikisi de bunun altındaysa ekranda "belirsizliğin altında" denir.
- Sınırın **üstündeki** farkta da "model aynı başı bazen farklı işaretliyor, iki maskeyi kontrol et" uyarısı çıkar.
- Sınırın altında olmak "değişmedi" demek değildir. Örnek: 40 cm³'lük bir tümörde sınır yaklaşık 18 cm³ çıktı; oradaki gerçek
  10 cm³'lük büyüme haritada doğru yerde görünür ama "belirsizliğin altında" diye işaretlenir.
- MSD hastalarının bir kısmı modelin eğitiminde kullanılmış olabilir; yeni hastada oynama daha fazla olabilir.
  **Model değişince yeniden ölçülmelidir:** `python -m src.change.calibrate --help`.

### Bilinen büyüme ve küçülme
MSD, 15 hasta; bilinen 0-10 cm³ parçalar eklendi/çıkarıldı, iki tarih ayrı konumlara taşındı. Net değişim en çok 0,01 cm³ hatayla bulundu.
Büyüyen ve küçülen kısımlar ayrı ayrı 0,4-4,0 cm³ (tümörün %1,4-3,8'i) fazla çıktı: ince kenar farkları iki tarafa da eklenir.

### Yeni ayrı odak
Tanım: yeni maskede, önceki maskenin hiçbir yerine 3 mm'den yakın olmayan, en az 0,1 cm³'lük bağlı parça; önceki çekim orayı göstermiyorsa sayılmaz.
Değişmeyen tümörde maske aynıysa yalancı odak çıkmadı (15 hasta; 15 büyüme denemesinde de çıkmadı); model yeniden işaretleyince 17 hastanın 2'sinde çıktı (1,2 ve 0,15 cm³).
Eski tümöre bitişik büyüme "yeni odak" değildir.

## Gerçek hastalarda göz denetimi
Hizalanmış görüntüler dama tahtası ve iki renkli üst üste bindirme ile incelendi (4 hasta), 3 hastanın haritasına da bakıldı: orta hat, karıncıklar, damarlar ve beyin
kıvrımları üst üste geliyor. Belirgin kayma ameliyat boşluğunun çevresinde görülüyor.

## Sınırlar
- **Beyin yer değiştirir.** Ödem çekilince ya da ameliyattan sonra doku kayar. Yöntem katıdır, bunu düzeltmez; tümör çevresindeki kayma büyüme ya da
  küçülme gibi görünebilir.
- Harita iki **maskenin** farkıdır. Maske yanlışsa harita da yanlıştır. Ameliyat boşluğu, ışınlama etkisi ve tümör ayrımı yapmaz.
- Aynı hastanın değişiklik olmadan iki kez çekildiği gerçek veri bulunmadı; "değişmeyen tümör" ölçümü yapaydır.
- 1 mm'den kalın kesitlerde sınırın voksel boyuyla büyütülmesi bir varsayımdır, ayrıca ölçülmedi.
- Gerçek hasta sayısı azdır (12) ve hepsi aynı merkezdendir.
