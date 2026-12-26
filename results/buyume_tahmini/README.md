# Büyüme tahmini denemesi: tahmin edilemedi

**Sonuç:** Tümörün bir sonraki çekimde nerede ve ne kadar olacağını, "hiç değişmez" demekten daha iyi bilen bir yöntem bulamadık. Bu yüzden programda böyle bir özellik **yok**. Kurallar veriyi görmeden yazıldı: [çalışma belgesi](../../docs/superpowers/specs/2026-12-26-buyume-tahmini-tasarim.md).

Veri: MU-Glioma-Post (Missouri Üniversitesi, TCIA, [10.7937/7K9K-3C83](https://doi.org/10.7937/7K9K-3C83), CC BY 4.0), ameliyat sonrası takip çekimleri. Test: yönteme hiç gösterilmeyen 33 hasta, 75 çekim çifti, **bir kez** açıldı.

| Ölçüt (testten önce konan şart) | Ölçülen | Geçti mi |
|---|---|---|
| Örtüşme (Dice) "hiç değişmez"den kesin iyi olmalı | 0,595'e karşı 0,589; fark +0,006 (%95 aralık −0,012 … +0,023) | Hayır |
| Hacim hatası daha kötü olmamalı | hata ortalama 5,9 cm³ **daha büyük** (0,3 … 11,2) | Hayır |
| %80'lik hacim aralığı hastaların %70-90'ını kapsamalı | %75 | Evet |

Herkesin tümörünü 1 mm genişletmek de modelle aynı sonucu verdi (fark −0,001; −0,018 … +0,015). 18 hastada model, 15 hastada "hiç değişmez" daha iyiydi.

## Ne öğrendik
- **Geçen süre işe yaramadı.** Hizalanmış çekimlerde en iyi sabit büyüme hızı 0 çıktı. Hastanın kendi hacim gidişini sürdürmek "hiç değişmez"den kötüydü.
- **Ön sonuç yanıltıcıydı.** Geliştirme ve seçim hastalarında fark +0,037 (çapraz doğrulama) idi, testte +0,006'ya indi. Ayrı test grubu bunun için var.
- **Büyüyen tümörlerde bir iz var** (25 çift, +0,050; +0,026 … +0,076), ama hangi tümörün büyüyeceği önceden bilinmediği için kullanılamaz. Bu bölme sonuç bilinerek yapıldı, kanıt değildir.
- **Veri setinde bir tuzak var.** Aynı hastanın çekimleri çoğu kez üst üste oturmuyor: geliştirme ve seçimdeki 227 çiftin 103'ünde kayma 2 mm'den fazla. Hizalamadan yapılan kıyaslama baş kaymasını tümör değişimi sanır.

## Sınırlar
- Tedavi hesaba katılmadı. Hastaların çoğu bu sürede ışın ve ilaç tedavisi almıştı; tümörün gidişini bunlar da belirler.
- İkinci ameliyatın tarihi veri setinde yok; dolaylı bir kuralla ayıklandı.
- 33 hasta küçük bir farkı ayırt etmeye yetmez. Sonuç "imkânsız" değil, "bu veri ve bu yöntemlerle gösterilemedi" demektir.
- Uzman çizimleri de çekimden çekime oynar.

## Dosyalar
`test.json`: özet ve 75 çiftin tek tek sonuçları. `kod/`: denemenin betikleri, depo kökünden çalışır, veriyi `mu/` klasörüne koyar (yaklaşık 45 GB boş yer). Sıra: `indir`, `ciftler`, `hizala`, `basit_yontemler`, `onbellek`, `ozellikler`, `model`, `denetimler`, `son_test`. Fazladan `pandas`, `openpyxl`, `lightgbm` gerekir.
