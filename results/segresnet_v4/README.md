# v4: test sonucu (28 Aralık 2026), yayımlanmadı

v4 = BraTS 2021 etiket tanımı + UTSW-Glioma'dan evre 2-3 hastaları, v3 tarifi, 132 epoch. Kurallar eğitimden önce yazıldı (`docs/superpowers/specs/2026-12-27-v4-model-tasarim.md`); test bir kez açıldı. **Dört şarttan biri tutmadı, bu yüzden v4 kurala göre yayımlanmaz ve programdaki model v3 olarak kalır.**

| Şart | v3 | v4 | Fark (%95 aralık) | Sonuç |
|---|---|---|---|---|
| 1. UCSF evre 2-3, ET Dice (99 hasta) | 0,468 | 0,792 | +0,324 (+0,228 / +0,423) | tuttu |
| 2. Aynı grupta tamamen kaçırılan ET (24 hastada) | 7 | 10 | en çok 7 olmalıydı | **tutmadı** |
| 3. UCSF evre 4, (WT+ET)/2 (103 hasta) | 0,892 | 0,893 | +0,001 (−0,006 / +0,006) | tuttu |
| 4. Kendi 55 hastamız, (WT+ET)/2 | 0,834 | 0,861 | +0,027 (−0,001 / +0,061) | tuttu |

UTSW testi (90 hasta, şart değil): ET 0,752 / 0,863, fark +0,112 (+0,048 / +0,183). Olmayan ET çizilen: 23 hastada 12 / 2.

## Ne anlama geliyor
- Kazanç, **olmayan ET'yi çizmemekten** geliyor: UCSF evre 2-3'te ET'si olmayan 75 hastada uydurma 39'dan 6'ya indi.
- ET gerçekten varken v4 bu grupta daha iyi değil: 24 hastada ET Dice 0,430'dan 0,393'e, UTSW'nin evre 2-3 ET'li 10 hastasında 0,732'den 0,639'a. Model temkinli oldu. 2. şart tam bunun için konmuştu.
- Kaçırılan 10 ET'nin hepsi 1,5 cm³'ten küçük. v3 de aynı grupta 7 odak kaçırmıştı.
- TC ve üç bölgeli ortalamadaki artış (UCSF 0,690 / 0,858) **başarı sayılmaz**: v3 başka bir etiket tanımıyla eğitildi, artışın çoğu tanımdan gelir.

Bu bölümdeki alt grup sayıları sonuç görüldükten sonra hesaplandı. Dosyalar: `karar.json` (dört şart), hasta tabloları `kendi/`, `utsw/`, `ucsf/`. Model: SHA-256 `fcd7fd01…5d47a3`, depoda değildir.
