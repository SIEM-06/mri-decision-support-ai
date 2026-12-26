# Büyüme tahmini denemesi: kurallar

> **Durum:** 26 Aralık 2026'da, veri indirilmeden ve hiçbir sonuç görülmeden yazıldı. Sonuç görüldükten sonra ana ölçüt, hasta ayrımı ve karar kuralı değiştirilmez. Zorunlu bir düzeltme olursa altına tarih ve sebebiyle eklenir.

**Soru:** Bugünkü çekime bakarak bir sonraki çekimde tümörün nerede olacağını, "hiç değişmez" demekten daha iyi söyleyebilir miyiz?

Bu bir araştırma denemesidir. NeuraScan'in mevcut kuralı (prognoz yok) geçerlidir; karar kuralı sağlanmadan programa hiçbir şey eklenmez. "Dünyada ilk" denmez: daha önce yayımlanmış çalışmalar var ([2309.05406](https://arxiv.org/abs/2309.05406), [2509.10824](https://arxiv.org/abs/2509.10824), [2606.05113](https://arxiv.org/abs/2606.05113)).

## Veri
MU-Glioma-Post (TCIA, [10.7937/7K9K-3C83](https://doi.org/10.7937/7K9K-3C83), CC BY 4.0): 203 hasta, ameliyat sonrası 596 çekim; maskeler otomatik çizilmiş, radyologlar düzeltmiş.

Başlamadan doğrulanacaklar; biri tutmazsa durulur ve yazılır:
- Çekimler arasındaki gün sayısı klinik tabloda var mı? Yoksa tahmin zamana bağlanamaz.
- Etiketler: 1 kontrast tutmayan çekirdek, 2 çevredeki FLAIR parlaklığı, 3 kontrast tutan, 4 ameliyat boşluğu.
- Bir hastanın bütün çekimleri aynı ızgarada mı?

## Örnek
- Bir örnek: aynı hastanın **art arda** iki çekimi. Girdi yalnızca birinci ve daha önceki çekimlerdir. İkinci çekimin tarihi verilir, kendisi verilmez.
- İki çekim arasında ameliyat varsa örnek dışarıdadır ve sayısı yazılır. Işın ve ilaç tedavisi dışarı alma sebebi değildir; tahmin "tedavi bildiğimiz gibi sürerse" anlamına gelir.
- Bölge iki çekimde de boşsa Dice hesaplanmaz, sayısı yazılır.
- Hastalar, kimliğin özetine göre %60 geliştirme, %20 seçim, %20 test olarak ayrılır (`split_of`). Bir hasta tek gruptadır. Test grubu bir kez, yöntem seçildikten sonra açılır.

## Karşılaştırılanlar
1. **Hiç değişmez:** bir sonraki maske bugünkünün aynısıdır. Geçilmesi gereken budur.
2. **Sabit hızla kenar kayması:** sınır her yerde günde aynı miktarda kayar; hız geliştirme grubundan.
3. **Hastanın kendi hızı:** önceki iki çekimin hacim eğilimi sürer.
4. **Görüntüye bakan model:** ancak 2 ve 3 kurulduktan sonra.

## Ölçütler
- **Ana ölçüt:** tüm tümör (1+2+3, boşluk hariç) için Dice; yöntem eksi "hiç değişmez". Önce hastanın örnekleri ortalanır, sonra hastalar üzerinden ortalama ve bootstrap %95 aralığı alınır.
- **İkincil:** kontrast tutan bölgede aynı fark; hacim hatası (cm³); hacim aralığının gerçekte ne sıklıkla tuttuğu.

## Karar kuralı
Yöntem programa ancak şunların **hepsi** olursa önerilir:
1. Test hastalarında ana farkın %95 aralığı bütünüyle 0'ın üstünde.
2. Hacim hatası "hiç değişmez"den kötü değil (farkın aralığı bütünüyle 0'ın üstünde değil).
3. %80 diye verilen hacim aralığı test hastalarının %70 ile %90'ında tutuyor.

Olmazsa sonuç "tahmin edilemedi" diye yazılır. Olursa bile ekranda "hiç değişmez" sonucu yanında gösterilir, ayrıca başka bir veri setinde ölçülmeden yayımlanmaz.

## Ek 1 (26 Aralık 2026, tahmin sonucu görülmeden önce)
Veri indirildi (Hugging Face `sbandred/mu-glioma-post-raw`, sürüm `f6acd4d`). Üç ön koşul da tuttu: gün sayıları klinik tabloda, etiketler beklendiği gibi, 594 maskenin hepsi aynı ızgarada.

**Zorunlu düzeltme:** Tabloda ikinci ameliyatın **tarihi yok**; yalnızca birden çok ameliyat olup olmadığı yazıyor (51 hasta). Bu yüzden "arada ameliyat varsa dışarıda" kuralı şöyle uygulanır:
- Birden çok ameliyatı olan hastada yalnızca ikinci çekimi ilk ilerleme tarihinden sonra **olmayan** örnekler kalır. İkinci ameliyatın genellikle ilerleme üzerine yapıldığı varsayılmıştır; tek tek doğrulanamaz.
- Birinci çekimi ilk ameliyattan önce olan ve gün sırası bozuk ya da günü yazılmamış örnekler dışarıdadır.

Kalan: geliştirme 159 örnek / 76 hasta, seçim 68 / 28, test 75 / 33. Maske, bugünkü ameliyat boşluğunun içine doğru büyütülmez.

## Ek 2 (26 Aralık 2026, test hastaları açılmadan önce; geliştirme ve seçim sonuçları görüldükten sonra)
İlk kıyaslamada "hiç değişmez" örtüşmesi yalnızca 0,45 çıktı. Sebebi arandı: veri setinde bir hastanın çekimleri aynı ızgarada, ama **birbirinin üstüne oturmuyor**. Geliştirme ve seçim grubundaki 225 örneğin 64'ünde baş 2 mm'den fazla kaymış. Bu haliyle ölçülen şey tümörün değişimi değil, büyük ölçüde baş kaymasıdır; ilk sayılar sonuç sayılmaz.

**Düzeltme (bütün gruplara aynı):** Sonraki çekim önceki çekimin üstüne, programda zaten bulunan döndürme ve kaydırmayla (`src/change/register.py`, ayarları değiştirilmeden) oturtulur. Hizalama tümörü ve ameliyat boşluğunu görmez. Kenar uyumu programın kendi sınırının altında kalan örnekler dışarıda bırakılır ve sayılır. Bütün yöntemler ve "hiç değişmez" aynı hizalanmış örneklerde ölçülür. Başarı kuralı değişmedi.

## Ek 3 (26 Aralık 2026, test hastaları açılmadan hemen önce): dondurulan yöntem
Hizalanmış geliştirme (75 hasta) ve seçim (27 hasta) sonuçları, örtüşmede "hiç değişmez"den fark:

| Yöntem | Geliştirme | Seçim |
|---|---|---|
| Hiç değişmez (örtüşme) | 0,500 | 0,502 |
| Sabit kenar hızı | en iyi hız 0 çıktı, fark yok | fark yok |
| Kendi hacim gidişi | −0,028 (−0,041 … −0,016) | −0,037 (−0,062 … −0,015) |
| Görüntü modeli | +0,026 (+0,009 … +0,043), çapraz doğrulama | +0,056 (+0,018 … +0,094) |

**Test edilecek tek yöntem:** her nokta için "sonraki çekimde tümör olur mu" diyen karar ağaçları (LightGBM, 200 ağaç). Girdi: bugünkü dört çekim, bugünkü maskeye uzaklıklar, beyindeki yer, hacimler, tanıdan beri geçen gün. Geliştirme ve seçim hastalarıyla eğitilir. Eşik 0,30: hacim hatasını büyütmediği için. Kod özeti (sha256): `22bc1213ea4e44d6`.

**Testten önce bilinen iki uyarı:**
1. İki çekim arasında geçen günü modelden saklamak sonucu kötüleştirmedi (+0,037'ye karşı +0,034). Yani model büyüme **hızını** değil, tümörün **nerede** olabileceğini öğreniyor. Test edilen sürüm bu yüzden geçen günü kullanmaz.
2. Kazanç büyüyen tümörlerde (+0,075); değişmeyenlerde model "hiç değişmez"den **kötü** (−0,033).

Yan karşılaştırma: herkesi 1 mm genişletmek tek başına +0,010 veriyor; model bunun üstünde olmalı.

## Sonuç (26 Aralık 2026): tahmin edilemedi
Test bir kez açıldı (33 hasta, 75 örnek). Üç şarttan ikisi tutmadı: örtüşme farkı +0,006 (−0,012 … +0,023), hacim hatası 5,9 cm³ daha büyük (0,3 … 11,2). Özellik programa girmez. Ayrıntı: `results/buyume_tahmini/README.md`.
