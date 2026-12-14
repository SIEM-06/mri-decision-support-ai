# Model kartı: NeuraScan 3D SegResNet

> Bu dosya `python -m src.brats.model_card` ile, aşağıda adı geçen sonuç dosyalarından
> otomatik üretildi. Elle sayı eklemeyin; sonuçlar değişirse komutu yeniden çalıştırın.

> **Tıbbi cihaz değildir.** Bu model bir öğrenci araştırma projesidir. Teşhis ya da tedavi
> kararı için kullanılamaz; her çıktı uzman bir radyolog tarafından kontrol edilmelidir.

## Model

- Mimari: 3D SegResNet (MONAI).
- Girdi: 4 MR sekansı, bu sırayla: FLAIR, T1, T1ce, T2.
- Çıktı: 3 iç içe bölge: TC (tümör çekirdeği), WT (tüm tümör), ET (kontrast tutan tümör).

## Veri ve eğitim

- Veri seti: Kaggle girdisi /kaggle/input/datasets/awsaf49/brats20-dataset-training-validation/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData (368 hasta klasörü)
- Hasta ayrımı (`split.json`): 369 hasta = 259 eğitim (train) / 55 doğrulama (val) / 55 test.
- Ayrım hasta bazındadır: bir hastanın hiçbir görüntüsü iki grupta birden yer almaz.
- Tamamlanan epoch sayısı (`history.json`): 100
- Test edilen ağırlıklar: 90. epoch sonundaki ağırlıklar (doğrulama Dice'ı en yüksek olan, `best_model.pt`).
- En yüksek doğrulama (val) ortalama Dice: 0.8221

## Test sonuçları

Model eğitim sırasında hiç görmediği **55 test hastasında** ölçüldü (`test_summary.json`).

Değerlendirme ayarları: test-time augmentation (TTA) kapalı, küçük parça temizleme kapalı.

### Dice (0 ile 1 arası, yüksek iyi)

| Bölge | Ortalama | Medyan | En kötü vaka |
|---|---|---|---|
| Tümör çekirdeği (TC) | 0.8253 | 0.9147 | 0.0349 |
| Tüm tümör (WT) | 0.9098 | 0.9234 | 0.7400 |
| Kontrast tutan tümör (ET) | 0.7191 | 0.8481 | 0.0000 |

### HD95 (milimetre, düşük iyi)

| Bölge | Ortalama | Medyan | En iyi | En kötü | Tanımsız vaka |
|---|---|---|---|---|---|
| Tümör çekirdeği (TC) | 8.46 | 3.32 | 1.00 | 70.39 | 0 |
| Tüm tümör (WT) | 7.61 | 3.61 | 1.41 | 90.08 | 0 |
| Kontrast tutan tümör (ET) | 9.07 | 3.00 | 0.00 | 110.33 | 3 |

HD95, tahminin sınırı ile uzman maskesinin sınırı arasındaki uzaklığın %95'lik değeridir. Bölge hem tahminde hem gerçekte yoksa 0 sayılır. Bölge yalnızca birinde varsa (model kaçırdı ya da uydurdu) HD95 tanımsızdır: ortalamaya katılmaz, "Tanımsız vaka" sütununda sayılır. Bu vakaların Dice değeri 0'dır.

## Kullanım amacı

- Araştırma ve eğitim: beyin MR'ında glioma bölgelerini işaretleme ve hacim ölçme denemeleri.
- Yalnızca uzman denetiminde, karar destek fikrini göstermek için yerel bir prototip.

## Sınırlar

1. **Tıbbi cihaz değildir.** Herhangi bir düzenleyici onayı yoktur; teşhis için kullanılamaz.
2. **Yalnızca glioma görmüştür.** Menenjiyom, metastaz, inme, MS gibi durumları tanımaz; onlarda yanlış işaretleme yapabilir ya da hiçbir şey işaretlemeyebilir.
3. **Yalnızca BraTS gibi hazırlanmış girdi.** Dört sekans birbirine hizalanmış, kafatası çıkarılmış ve 1 mm vokselli olmalıdır. Ham hastane DICOM serilerinde sonuç güvenilir değildir.
4. **Dört sekansın dördü de gerekir.** Biri eksikse model çalışmaz.
5. **Sağlıklı beyin görmemiştir.** "Tümör var mı" sorusu için eğitilmedi; "tümör nerede" sorusu için eğitildi.
6. **Tek veri setinde ölçüldü.** Başka hastanelerin cihazlarına ve hastalarına genellenmeyebilir; dış veriyle doğrulanmamıştır.

## Kaynak dosyalar

- `test_summary.json`: test sonuçları (`python -m src.brats.evaluate`)
- `history.json`: eğitim geçmişi (`python -m src.brats.train`)
- `split.json`: hasta ayrımı
