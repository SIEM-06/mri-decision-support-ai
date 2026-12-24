# Model kartı: NeuraScan 3D SegResNet

> Bu dosya `python -m src.brats.model_card` ile, aşağıda adı geçen sonuç dosyalarından
> otomatik üretildi. Elle sayı eklemeyin; sonuçlar değişirse komutu yeniden çalıştırın.

> **Tıbbi cihaz değildir.** Bu model bir öğrenci araştırma projesidir. Teşhis ya da tedavi
> kararı için kullanılamaz; her çıktı uzman bir radyolog tarafından kontrol edilmelidir.

## Model

- Mimari: 3D SegResNet (MONAI).
- Girdi: 4 MR sekansı, bu sırayla: FLAIR, T1, T1ce, T2.
- Çıktı: 3 iç içe bölge: TC (tümör çekirdeği), WT (tüm tümör), ET (kontrast tutan tümör).
- Ağırlık dosyasının özeti (sha256): `6668a1cbaba7f38b4a463a26043731dafa16ce913774586c2ca826c4561224a4`. Aşağıdaki sonuçlar yalnızca bu dosya için geçerlidir.

## Veri ve eğitim

- Veri seti: BraTS2020 eğitim seti (Kaggle: awsaf49/brats20-dataset-training-validation), 369 hasta
- Hasta sayısı hakkında: Eğitim defterinin çıktısında "368 hasta klasörü" yazıyordu; doğru sayı 369'dur. Defter yalnızca adı `_seg.nii` ile biten maskeleri sayıyordu; bir hastanın maskesi `_Segm.nii` diye adlandırılmıştır (`src/brats/data.py` içindeki nota göre 355 numaralı hasta). Eğitim kodu bu adı da tanır: `split.json` 1'den 369'a kadar bütün hastaları içerir.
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

#### Ortalamalar ne kadar kesin, kaç hastada kötü sonuç var?

| Bölge | Ortalama Dice | %95 güven aralığı | Dice 0.5'in altında | Dice tam 0 |
|---|---|---|---|---|
| Tümör çekirdeği (TC) | 0.825 | 0.766 - 0.878 | 6 / 55 hasta | 0 / 55 hasta |
| Tüm tümör (WT) | 0.910 | 0.895 - 0.924 | 0 / 55 hasta | 0 / 55 hasta |
| Kontrast tutan tümör (ET) | 0.719 | 0.641 - 0.790 | 9 / 55 hasta | 5 / 55 hasta |

Aralık bootstrap ile hesaplandı (`src/brats/test_stats.py`, tohum 2026): 55 hastadan yerine koyarak tekrar tekrar örnek çekilir ve ortalamaların ortadaki %95'i alınır. **Bunlar grup sonucudur; tek bir hastadaki sonucun güveni değildir.**

### HD95 (milimetre, düşük iyi)

| Bölge | Ortalama | Medyan | En iyi | En kötü | Tanımsız vaka |
|---|---|---|---|---|---|
| Tümör çekirdeği (TC) | 8.46 | 3.32 | 1.00 | 70.39 | 0 |
| Tüm tümör (WT) | 7.61 | 3.61 | 1.41 | 90.08 | 0 |
| Kontrast tutan tümör (ET) | 9.07 | 3.00 | 0.00 | 110.33 | 3 |

HD95, tahminin sınırı ile uzman maskesinin sınırı arasındaki uzaklığın %95'lik değeridir. Bölge hem tahminde hem gerçekte yoksa 0 sayılır. Bölge yalnızca birinde varsa (model kaçırdı ya da uydurdu) HD95 tanımsızdır: ortalamaya katılmaz, "Tanımsız vaka" sütununda sayılır. Bu vakaların Dice değeri 0'dır.

**Dikkat:** Kontrast tutan tümör (ET) için HD95 ortalaması ve medyanı 55 hastanın 52 tanesinden hesaplandı. Dışarıda kalan 3 vaka en kötü sonuçlardır (bölge tümüyle kaçırıldı ya da uyduruldu); yani bu HD95 değerleri gerçekte olduğundan iyi görünür.

## Kullanım amacı

- Araştırma ve eğitim: beyin MR'ında glioma bölgelerini işaretleme ve hacim ölçme denemeleri.
- Yalnızca uzman denetiminde, karar destek fikrini göstermek için yerel bir prototip.

## Sınırlar

1. **Tıbbi cihaz değildir.** Herhangi bir düzenleyici onayı yoktur; teşhis için kullanılamaz.
2. **Yalnızca glioma görmüştür.** Menenjiyom, metastaz, inme, MS gibi durumları tanımaz; onlarda yanlış işaretleme yapabilir ya da hiçbir şey işaretlemeyebilir.
3. **Yalnızca BraTS gibi hazırlanmış girdi.** Dört sekans birbirine hizalanmış, kafatası çıkarılmış ve 1 mm vokselli olmalıdır. Ham hastane DICOM serilerinde sonuç güvenilir değildir. (Eksen sırası önemli değildir: her dosya analizden önce eğitim düzeni olan LPS'ye çevrilir.)
4. **Dört sekansın dördü de gerekir.** Biri eksikse model çalışmaz.
5. **Sağlıklı beyin görmemiştir.** "Tümör var mı" sorusu için eğitilmedi; "tümör nerede" sorusu için eğitildi.
6. **Tek veri setinde ölçüldü.** Başka hastanelerin cihazlarına ve hastalarına genellenmeyebilir; başka merkezin sonuçları bu kartta değil, `docs/MODEL_EGITIMI.md` 12. bölümdedir.

## Kaynak dosyalar

- `test_summary.json`: test sonuçları (`python -m src.brats.evaluate`)
- `history.json`: eğitim geçmişi (`python -m src.brats.train`)
- `split.json`: hasta ayrımı
- `test_per_case.csv`: hasta başına test sonuçları
- `model.json`: ağırlık dosyasının özeti ve veri seti bilgisi
