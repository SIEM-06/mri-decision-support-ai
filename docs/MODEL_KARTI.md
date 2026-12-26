# Model kartı: NeuraScan 3D SegResNet

> Bu dosya `python -m src.brats.model_card` ile, aşağıda adı geçen sonuç dosyalarından
> otomatik üretildi. Elle sayı eklemeyin; sonuçlar değişirse komutu yeniden çalıştırın.

> **Tıbbi cihaz değildir.** Bu model bir öğrenci araştırma projesidir. Teşhis ya da tedavi
> kararı için kullanılamaz; her çıktı uzman bir radyolog tarafından kontrol edilmelidir.

## Model

- Mimari: 3D SegResNet (MONAI).
- Girdi: 4 MR sekansı, bu sırayla: FLAIR, T1, T1ce, T2.
- Çıktı: 3 iç içe bölge: TC (tümör çekirdeği), WT (tüm tümör), ET (kontrast tutan tümör).
- Ağırlık dosyasının özeti (sha256): `9bb7cf5391768e502a42bc8cfb396a59872f66df30efd71211129112fa6ec855`. Aşağıdaki sonuçlar yalnızca bu dosya için geçerlidir.

## Veri ve eğitim

- Veri seti: BraTS2020 eğitim seti (Kaggle: awsaf49/brats20-dataset-training-validation), 369 hasta
- Hasta ayrımı (`split.json`): 369 hasta = 259 eğitim (train) / 55 doğrulama (val) / 55 test.
- Ayrım hasta bazındadır: bir hastanın hiçbir görüntüsü iki grupta birden yer almaz.
- Tamamlanan epoch sayısı (`history.json`): 494
- Test edilen ağırlıklar: 485. epoch sonundaki ağırlıklar (doğrulama Dice'ı en yüksek olan, `best_model.pt`).
- En yüksek doğrulama (val) ortalama Dice: 0.8610

## Test sonuçları

Model eğitim sırasında hiç görmediği **55 test hastasında** ölçüldü (`test_summary.json`).

Değerlendirme ayarları: test-time augmentation (TTA) kapalı, küçük parça temizleme kapalı.

### Dice (0 ile 1 arası, yüksek iyi)

| Bölge | Ortalama | Medyan | En kötü vaka |
|---|---|---|---|
| Tümör çekirdeği (TC) | 0.8734 | 0.9335 | 0.0383 |
| Tüm tümör (WT) | 0.9208 | 0.9314 | 0.7554 |
| Kontrast tutan tümör (ET) | 0.7463 | 0.8611 | 0.0000 |

#### Ortalamalar ne kadar kesin, kaç hastada kötü sonuç var?

| Bölge | Ortalama Dice | %95 güven aralığı | Dice 0.5'in altında | Dice tam 0 |
|---|---|---|---|---|
| Tümör çekirdeği (TC) | 0.873 | 0.827 - 0.911 | 4 / 55 hasta | 0 / 55 hasta |
| Tüm tümör (WT) | 0.921 | 0.909 - 0.932 | 0 / 55 hasta | 0 / 55 hasta |
| Kontrast tutan tümör (ET) | 0.746 | 0.665 - 0.818 | 9 / 55 hasta | 6 / 55 hasta |

Aralık bootstrap ile hesaplandı (`src/brats/test_stats.py`, tohum 2026): 55 hastadan yerine koyarak tekrar tekrar örnek çekilir ve ortalamaların ortadaki %95'i alınır. **Bunlar grup sonucudur; tek bir hastadaki sonucun güveni değildir.**

### HD95 (milimetre, düşük iyi)

| Bölge | Ortalama | Medyan | En iyi | En kötü | Tanımsız vaka |
|---|---|---|---|---|---|
| Tümör çekirdeği (TC) | 4.98 | 2.83 | 1.00 | 27.95 | 0 |
| Tüm tümör (WT) | 5.61 | 3.00 | 1.00 | 27.00 | 0 |
| Kontrast tutan tümör (ET) | 4.38 | 2.24 | 0.00 | 29.70 | 5 |

HD95, tahminin sınırı ile uzman maskesinin sınırı arasındaki uzaklığın %95'lik değeridir. Bölge hem tahminde hem gerçekte yoksa 0 sayılır. Bölge yalnızca birinde varsa (model kaçırdı ya da uydurdu) HD95 tanımsızdır: ortalamaya katılmaz, "Tanımsız vaka" sütununda sayılır. Bu vakaların Dice değeri 0'dır.

**Dikkat:** Kontrast tutan tümör (ET) için HD95 ortalaması ve medyanı 55 hastanın 50 tanesinden hesaplandı. Dışarıda kalan 5 vaka en kötü sonuçlardır (bölge tümüyle kaçırıldı ya da uyduruldu); yani bu HD95 değerleri gerçekte olduğundan iyi görünür.

## Kullanım amacı

- Araştırma ve eğitim: beyin MR'ında glioma bölgelerini işaretleme ve hacim ölçme denemeleri.
- Yalnızca uzman denetiminde, karar destek fikrini göstermek için yerel bir prototip.

## Sınırlar

1. **Tıbbi cihaz değildir.** Herhangi bir düzenleyici onayı yoktur; teşhis için kullanılamaz.
2. **Yalnızca glioma görmüştür.** Menenjiyom, metastaz, inme, MS gibi durumları tanımaz; onlarda yanlış işaretleme yapabilir ya da hiçbir şey işaretlemeyebilir.
3. **Yalnızca BraTS gibi hazırlanmış girdi.** Dört sekans birbirine hizalanmış, kafatası çıkarılmış ve 1 mm vokselli olmalıdır. Ham hastane DICOM serilerinde sonuç güvenilir değildir. (Eksen sırası önemli değildir: her dosya analizden önce eğitim düzeni olan LPS'ye çevrilir.)
4. **Eksik sekansla çalışır, ama daha az bilgiyle.** Yukarıdaki sonuçlar dört sekansla ölçüldü; eksik sekansla sonuçlar `test_missing_table.json` dosyasındadır (ölçüldüyse) ve bunların yerine geçmez.
5. **Sağlıklı beyin görmemiştir.** "Tümör var mı" sorusu için eğitilmedi; "tümör nerede" sorusu için eğitildi.
6. **Tek veri setinde ölçüldü.** Başka hastanelerin cihazlarına ve hastalarına genellenmeyebilir; başka merkezin sonuçları bu kartta değil, `docs/MODEL_EGITIMI.md` 12. bölümdedir.

## Kaynak dosyalar

- `test_summary.json`: test sonuçları (`python -m src.brats.evaluate`)
- `history.json`: eğitim geçmişi (`python -m src.brats.train`)
- `split.json`: hasta ayrımı
- `test_per_case.csv`: hasta başına test sonuçları
- `model.json`: ağırlık dosyasının özeti ve veri seti bilgisi
