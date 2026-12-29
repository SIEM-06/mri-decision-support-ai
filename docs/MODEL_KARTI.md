# Model kartı: NeuraScan 3D SegResNet

> Bu dosya `python -m src.brats.model_card` ile, aşağıda adı geçen sonuç dosyalarından
> otomatik üretildi. Elle sayı eklemeyin; sonuçlar değişirse komutu yeniden çalıştırın.

> **Tıbbi cihaz değildir.** Bu model bir öğrenci araştırma projesidir. Teşhis ya da tedavi
> kararı için kullanılamaz; her çıktı uzman bir radyolog tarafından kontrol edilmelidir.

## Model

- Mimari: 3D SegResNet (MONAI).
- Girdi: 4 MR sekansı, bu sırayla: FLAIR, T1, T1ce, T2.
- Çıktı: 3 iç içe bölge: TC (tümör çekirdeği), WT (tüm tümör), ET (kontrast tutan tümör).
- Ağırlık dosyasının özeti (sha256): `f82218c4934261a8e172e2541a44f5985482845b0be20679c34cf12f88281f54`. Aşağıdaki sonuçlar yalnızca bu dosya için geçerlidir.

## Veri ve eğitim

- Veri seti: BraTS 2023 GLI (BraTS 2021 tanımıyla çizilmiş olanlar) ve UTSW-Glioma (elle düzeltilmiş maskeler), 1148 hasta
- Etiket tanımı: BraTS 2021'inkidir: kontrast tutmayan tümör çekirdeğe (TC) değil, ödemle birlikte 2 numaralı etikete girer. Bu yüzden bu modelin çekirdek hacmi eski modellerinkiyle (3.2 sürümünden önce) aynı şeyi ölçmez.
- Hasta ayrımı (`split.json`): 1148 hasta = 886 eğitim (train) / 117 doğrulama (val) / 145 test.
- Ayrım hasta bazındadır: bir hastanın hiçbir görüntüsü iki grupta birden yer almaz.
- Tamamlanan epoch sayısı (`history.json`): 102
- Test edilen ağırlıklar: 80. epoch sonundaki ağırlıklar (doğrulama Dice'ı en yüksek olan, `best_model.pt`).
- En yüksek doğrulama (val) ortalama Dice: 0.8686

## Test sonuçları

Model eğitim sırasında hiç görmediği **145 test hastasında** ölçüldü (`test_summary.json`).

Test grubu iki kaynaktandır: önceki modellerin de ölçüldüğü 55 BraTS2020 hastası ve 90 UTSW hastası. 55 hastanın düşük evreli olanlarının uzman maskeleri eski tanımla çizilmiştir; bu, TC ortalamasını düşürür. Bu test v4 için bir kez açılmıştı, v4.2 ile ikinci ve son kez kullanıldı; bağımsız, yeni bir testte doğrulama sayılmaz.

Değerlendirme ayarları: test-time augmentation (TTA) kapalı, küçük parça temizleme 30 voksel.

### Dice (0 ile 1 arası, yüksek iyi)

| Bölge | Ortalama | Medyan | En kötü vaka |
|---|---|---|---|
| Tümör çekirdeği (TC) | 0.7848 | 0.9400 | 0.0000 |
| Tüm tümör (WT) | 0.9103 | 0.9409 | 0.1143 |
| Kontrast tutan tümör (ET) | 0.8348 | 0.9176 | 0.0000 |

#### Ortalamalar ne kadar kesin, kaç hastada kötü sonuç var?

| Bölge | Ortalama Dice | %95 güven aralığı | Dice 0.5'in altında | Dice tam 0 |
|---|---|---|---|---|
| Tümör çekirdeği (TC) | 0.785 | 0.731 - 0.836 | 22 / 145 hasta | 16 / 145 hasta |
| Tüm tümör (WT) | 0.910 | 0.891 - 0.926 | 2 / 145 hasta | 0 / 145 hasta |
| Kontrast tutan tümör (ET) | 0.835 | 0.797 - 0.870 | 11 / 145 hasta | 6 / 145 hasta |

Aralık bootstrap ile hesaplandı (`src/brats/test_stats.py`, tohum 2026): 145 hastadan yerine koyarak tekrar tekrar örnek çekilir ve ortalamaların ortadaki %95'i alınır. **Bunlar grup sonucudur; tek bir hastadaki sonucun güveni değildir.**

### HD95 (milimetre, düşük iyi)

| Bölge | Ortalama | Medyan | En iyi | En kötü | Tanımsız vaka |
|---|---|---|---|---|---|
| Tümör çekirdeği (TC) | 4.95 | 2.00 | 0.00 | 84.67 | 16 |
| Tüm tümör (WT) | 6.94 | 3.00 | 1.00 | 100.24 | 0 |
| Kontrast tutan tümör (ET) | 4.31 | 1.41 | 0.00 | 85.16 | 6 |

HD95, tahminin sınırı ile uzman maskesinin sınırı arasındaki uzaklığın %95'lik değeridir. Bölge hem tahminde hem gerçekte yoksa 0 sayılır. Bölge yalnızca birinde varsa (model kaçırdı ya da uydurdu) HD95 tanımsızdır: ortalamaya katılmaz, "Tanımsız vaka" sütununda sayılır. Bu vakaların Dice değeri 0'dır.

**Dikkat:** Tümör çekirdeği (TC) için HD95 ortalaması ve medyanı 145 hastanın 129 tanesinden hesaplandı. Dışarıda kalan 16 vaka en kötü sonuçlardır (bölge tümüyle kaçırıldı ya da uyduruldu); yani bu HD95 değerleri gerçekte olduğundan iyi görünür.

**Dikkat:** Kontrast tutan tümör (ET) için HD95 ortalaması ve medyanı 145 hastanın 139 tanesinden hesaplandı. Dışarıda kalan 6 vaka en kötü sonuçlardır (bölge tümüyle kaçırıldı ya da uyduruldu); yani bu HD95 değerleri gerçekte olduğundan iyi görünür.

## Kullanım amacı

- Araştırma ve eğitim: beyin MR'ında glioma bölgelerini işaretleme ve hacim ölçme denemeleri.
- Yalnızca uzman denetiminde, karar destek fikrini göstermek için yerel bir prototip.

## Sınırlar

1. **Tıbbi cihaz değildir.** Herhangi bir düzenleyici onayı yoktur; teşhis için kullanılamaz.
2. **Yalnızca glioma görmüştür.** Menenjiyom, metastaz, inme, MS gibi durumları tanımaz; onlarda yanlış işaretleme yapabilir ya da hiçbir şey işaretlemeyebilir.
3. **Yalnızca BraTS gibi hazırlanmış girdi.** Dört sekans birbirine hizalanmış, kafatası çıkarılmış ve 1 mm vokselli olmalıdır. Ham hastane DICOM serilerinde sonuç güvenilir değildir. (Eksen sırası önemli değildir: her dosya analizden önce eğitim düzeni olan LPS'ye çevrilir.)
4. **Eksik sekansla çalışır, ama daha az bilgiyle.** Yukarıdaki sonuçlar dört sekansla ölçüldü; eksik sekansla sonuçlar `test_missing_table.json` dosyasındadır (ölçüldüyse) ve bunların yerine geçmez.
5. **Sağlıklı beyin görmemiştir.** "Tümör var mı" sorusu için eğitilmedi; "tümör nerede" sorusu için eğitildi.
6. **Bu karttaki test hastaları eğitimle aynı kaynaklardandır.** Başka hastanelerin cihazlarına ve hastalarına genellenmeyebilir; başka merkezin sonuçları bu kartta değil, `docs/MODEL_EGITIMI.md` 12. bölümdedir.

## Kaynak dosyalar

- `test_summary.json`: test sonuçları (`python -m src.brats.evaluate`)
- `history.json`: eğitim geçmişi (`python -m src.brats.train`)
- `split.json`: hasta ayrımı
- `test_per_case.csv`: hasta başına test sonuçları
- `model.json`: ağırlık dosyasının özeti ve veri seti bilgisi
