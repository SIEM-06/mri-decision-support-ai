# Örnek hasta: kaynak ve lisans

**Bu klasör, deponun MIT lisansının kapsamında DEĞİLDİR.** Lisansı: Creative Commons Attribution-ShareAlike 4.0
International (**CC BY-SA 4.0**), https://creativecommons.org/licenses/by-sa/4.0/

**Kaynak:** Medical Segmentation Decathlon, Task01 (Brain Tumour), vaka `BRATS_306`, https://medicaldecathlon.com

- Antonelli M. ve ark., "The Medical Segmentation Decathlon", Nature Communications 13, 4128 (2022).
- Task01 görüntüleri BraTS 2016/2017 yarışmalarının verisidir. Menze B. H. ve ark., "The Multimodal Brain Tumor
  Image Segmentation Benchmark (BRATS)", IEEE TMI 34(10), 1993-2024 (2015).

**Yapılan değişiklikler:** dört sekans ayrı dosyalara bölündü, LPS yönelimine çevrildi (yeniden örnekleme yok),
başlık metinleri silindi, int16 olarak yeniden sıkıştırıldı.

| Dosya | İçerik |
|---|---|
| `flair`, `t1`, `t1ce`, `t2` (`.nii.gz`) | gerçek çekim |
| `seg_1.nii.gz` | modelin gerçek çekimdeki çizimi |
| `seg_2.nii.gz` | modelin **yapay takip çekimindeki** çizimi |
| `sample.json` | yapay çekimin ayarları, modelin özeti (SHA-256), kullanılan sürümler |

**Yapay takip çekimi gerçek değildir.** Bu hastanın açık veride ikinci bir çekimi yok. İkinci çalışma, tümör bölgesi
düzgün biçimde küçültülerek bilgisayarla üretilir (`backend/sample.py`, `shrink_lesion`); uygulama bunu adında ve
açıklamasında söyler. Çalışma tarihleri temsilîdir.

**Çizimler eski (v2) modelindir** (`sample.json` içindeki SHA-256). Güncel v4.2 modeli bu çekimi biraz farklı çizer:
tüm tümör 29,3 yerine 26,8 cm³. v2 kontrast tutmayan tümörü çekirdeğe sayardı, v4.2 saymaz.

**Doğruluk kanıtı değildir.** Bu veri kümesi, modelin eğitildiği BraTS 2020 ile örtüşebilir; yani model bu hastayı
eğitimde görmüş olabilir. Örnek, aracın nasıl çalıştığını gösterir, ne kadar doğru olduğunu değil.

Yeniden üretmek için: `python -m backend.make_sample --scans <BRATS_306 klasörü>`
