# Radyolog çalışma ekranı

Tarayıcıda açılan, tamamen bu bilgisayarda çalışan arayüz. Hastaneden çıkan MR'ı açarsın; program beyni ayırır, sekansları hizalar, model tümör bölgelerini çizer, ekran bunu ölçüme ve düz cümleye çevirir. Önceki çekim varsa neyin nerede değiştiğini gösterir. Çizimi radyolog kontrol eder ve gerekirse düzeltir.

> Tıbbi cihaz değildir. Araştırma ve eğitim amaçlıdır; çıktıları teşhis için kullanılamaz.

![Açılış ekranı](img/baslangic.png)

![Vaka ekranı](img/vaka.png)

![3B görünüm](img/3b.png)

![Değişim haritası](img/degisim.png)

*Görüntüler programla gelen örnek hastadandır: açılıştaki kesit gerçek bir açık veri çekimi, alttaki ekranlar ondan bilgisayarla üretilmiş yapay takip çekimi. Haritadaki değişim bu yüzden gerçek değildir. Kaynak: Medical Segmentation Decathlon, Task01 (`BRATS_306`), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/deed.tr).*

## Çalıştırma

| Sistem | Nasıl |
|---|---|
| **Windows** | `NeuraScan-Baslat.bat` dosyasına çift tıkla |
| **Linux / macOS** | Terminalde `./baslat.sh` |
| **Elle** | `pip install -r requirements.txt`, sonra `python -m backend` |

64 bit Python 3.11, 3.12 ya da 3.13 gerekir. 3.14 henüz olmaz: DICOM yazan `highdicom` paketinin istediği `pyjpegls`'in o sürüm için hazır Windows dosyası yok, pip onu derlemeye çalışır. Windows'ta kurmak için: `winget install -e --id Python.Python.3.13`. Başlatıcı ilk açılışta `.venv` klasöründe bir sanal ortam kurar ve paketleri indirir: internet gerekir ve birkaç dakika sürer. Sonraki açılışlarda internet gerekmez; paketler yalnızca `requirements.txt` değişirse yeniden yüklenir.

Tarayıcı kendiliğinden `http://127.0.0.1:8000` adresini açar. Durdurmak için siyah pencerede Ctrl+C. 8000 doluysa sıradaki boş port kullanılır (8009'a kadar); belli bir port için `--port 8765` ekle. Tarayıcı açılmasın istersen `--no-browser` ekle. Program zaten çalışıyorsa ikinci kopya açılmaz, var olan sayfa gösterilir.

### Örnek hasta (model gerekmez)

Açılış ekranında **Örnek hastayı aç** düğmesine bas. Analizi hazır iki çekim gelir, model dosyası gerekmez:

- **Gerçek çekim (açık veri):** Medical Segmentation Decathlon, `BRATS_306`. Maske modelin kendi çizimidir.
- **Yapay takip çekimi:** gerçek değildir. İlk çekimin tümör bölgesi bilgisayarla küçültülmüştür, çünkü bu hastanın açık veride ikinci çekimi yoktur. Tedavi yanıtını göstermez. Takip karşılaştırmasında, haritada ve zaman çizelgesinde de "yapay" diye yazar.

Bu hasta modelin eğitim verisinde de bulunmuş olabilir. Örnek, aracın nasıl çalıştığını gösterir, ne kadar doğru olduğunu değil. Çalışma tarihleri temsilîdir. Görüntüler MIT değil **CC BY-SA 4.0** lisanslıdır; ayrıntı: [`backend/assets/sample/README.md`](../backend/assets/sample/README.md).

### Modeli bağlamak

`best_model.pt` dosyasını `models/` klasörüne koy ve sayfayı yenile. Model dosyası git'te yoktur. Dosya yarım kopyalanmışsa ya da bozuksa açılış ekranı bunu baştan söyler ve analiz başlatılmaz.

**Klasörün yeri:** NeuraScan'i OneDrive, Google Drive gibi eşitlenen bir klasöre koyma. Program hiçbir yere veri göndermez, ama eşitleme yazılımı vakaların görüntülerini buluta kopyalar. Windows masaüstü çoğu bilgisayarda OneDrive'ın içindedir. Böyle bir klasörde çalışınca ekranda uyarı çıkar; `C:\NeuraScan` gibi bir yer uygundur.

Test sonuçları model dosyasının özetine (SHA-256) göre gösterilir:

| Durum | Ekranda |
|---|---|
| Dosya, `results/` klasöründe sonucu yayımlanan modelin aynısı | Test sonuçları kendiliğinden görünür |
| Başka bir model, yanında `test_summary.json` var ama hangi dosyayla ölçüldüğü yazmıyor | Sonuç görünür, "doğrulanamadı" uyarısıyla |
| Yanındaki özet başka bir modelin | Sonuç gösterilmez |
| Sonuç dosyası yok | "Model test edilmedi" |

Başka bir yoldaki modeli kullanmak için `NEURASCAN_MODEL` ortam değişkenini o dosyaya ayarla.

CUDA destekli ekran kartı yoksa analiz işlemcide yapılır. 4 çekirdekli bir makinede tam boyutlu bir çekim yarım dakika ile bir dakika arasında sürdü; senin bilgisayarında farklı olabilir.

### Sahte veriyle demo model

`python -m backend.make_demo` küçük bir demo model ve sahte bir vaka üretir (birkaç dakika). Ekranları yükleme ve analiz dahil denemek içindir. Sonuçlarının tıbbi anlamı yoktur; ekran ve PDF bunu kırmızı uyarıyla yazar. `best_model.pt` varsa demo model kullanılmaz.

## Hastane çekimini açmak

Çekimin klasörünü, ZIP dosyasını, tek tek DICOM ya da NIfTI dosyalarını açılış ekranına bırak; istersen **Klasör seç** ya da **ZIP ya da dosya seç** düğmesini kullan. Diskin üzerindeki görüntüleyici program, web sayfası ve resim gibi dosyalar gönderilmez.

**1. Eşleştirme.** Program serileri ayırır, her birinin orta kesitini gösterir ve hangisinin FLAIR, T1, T1ce, T2 olduğunu **tahmin eder**. Tahminin dayanağı (çekim süreleri, seri adı, kontrast bilgisi) yanında yazar. Emin olamadığı sekansı boş bırakır. Son söz senindir: onaylamadan vaka oluşmaz ve analiz başlamaz.

- Seriyi üstteki listeden ya da alttaki satırın düğmelerinden değiştirirsin. Bir seri iki sekans olamaz; dolu bir seriyi seçersen ikisi yer değiştirir.
- Kullanılamayan seri (ör. yön bulma çekimi) nedeniyle birlikte listede kalır, seçilemez.
- Klasörde birden çok tarih varsa hangi çekimin açılacağını seçersin. Bir seferde bir çekim açılır; ötekini sonra aynı klasörden aç. Karşılaştırma için ikisine de aynı hasta etiketini yaz.
- İki tarihin hazırlanmış dosyaları aynı adları taşıyorsa (`1_onceki/t1.nii.gz`, `2_sonraki/t1.nii.gz`) klasörleri ya da ZIP'i birlikte açabilirsin: her klasör ayrı bir çekim olarak listelenir. Klasörü bilinmeyen aynı adlı iki NIfTI dosyası gönderilmez; hangisinin hangi çekime ait olduğu anlaşılamaz.
- Yarım inmiş ya da kopyalanmış NIfTI dosyası bu adımda işaretlenir. Yönü yazmayan NIfTI (sform ve qform kodu 0) açılır, ama sağ ve sol varsayım olduğu için vakada önemli uyarı kalır.
- RAR ve 7z açılmaz; önce klasöre çıkar.
- Yüklü model eksik sekansı desteklemiyorsa dört sekansın dördü de gerekir; ekran bunu baştan söyler. Destekliyorsa eksik sekansla analiz edilir, vakada uyarı olarak kalır.

**2. Hazırlık ve analiz.** Ekran hangi adımda olduğunu yazar: kesitler okunur, beyin kafatasından ayrılır, sekanslar üst üste hizalanır, görüntüler denetlenir, tümör çizilir, ölçülür. Sayfayı kapatsan da sürer.

Bir sekans güvenle hizalanamazsa **analiz yapılmaz**; hangi sekans olduğu ve hazırlığın nereye kadar geldiği yazılır. Hazırlık bitmeden duran vakanın ham dosyaları silinmiş olur; çekimi baştan açman gerekir.

Ham dosyalar hastanın adını ve yüzünü taşıyabilir. Geçici kopyaları hazırlık bitince, vazgeçince, sayfadan çıkınca ya da en geç bir saat sonra silinir. Kendi dosyaların yerinde kalır. Hazırlığın yöntemi ve ölçülen sınırları: [`HAZIRLIK_HATTI.md`](HAZIRLIK_HATTI.md).

## Hazırlanmış dört dosya

BraTS biçiminde dört dosyan varsa (birbirine hizalı, kafatası çıkarılmış, `.nii` ya da `.nii.gz`) açılış ekranındaki **Hazırlanmış dört dosyam var** bölümünü aç ve dördünü birlikte bırak. Adında `flair`, `t1`, `t1ce`, `t2` geçen dosyalar kendiliğinden eşleşir (`_seg` dosyası atlanır). Bu yolda hazırlık yapılmaz.

## Çalışma bilgisi

İsteğe bağlı üç bilgi: **hasta etiketi** (en fazla 80 karakter; hasta adı yerine bir kod yaz), **çalışma tarihi** (DICOM'da dosyadan gelir) ve **vaka adı**. Takip karşılaştırması ve zaman çizelgesi aynı etiketli çekimleri bulur. Etiket ve tarih sonradan *Çalışma bilgisi* bölümünden değişir.

Başarısız bir analiz, görüntüler hazırsa **Yeniden dene** ile dosyaları tekrar yüklemeden başlatılır. Program analiz sırasında kapanırsa vaka sonraki açılışta "yarıda kaldı" olarak işaretlenir.

### Reddedilen girdiler (hazırlanmış dört dosya)

Vaka hiç oluşmaz ya da analiz yapılmaz: okunamayan veya yarım inmiş dosya, 3 boyutlu olmayan hacim, farklı boyutlu sekanslar, NaN ya da sonsuz değer, aynı görüntünün iki sekansa yüklenmesi, bozuk konum bilgisi, 400 MB'tan büyük dosya. Dört sekansın konum bilgisi 0,01 mm'den fazla ayrılıyorsa vaka oluşur ama analiz hizasızlık hatasıyla durur.

### Girdi uyarıları

Analiz yapılır, ama ekranda ve PDF'te yazılır:

| Uyarı | Ne zaman | Önem |
|---|---|---|
| Konum bilgisi farklı | Sekansların konumları aynı değil (yukarıdaki sınırda analiz de durur) | Önemli |
| Boş sekans | Bütün değerler sıfır | Önemli |
| Neredeyse sabit sekans | Standart sapma, ortalamanın %1'inden az | Önemli |
| Voksel boyutu | Bir kenar 1 mm'den 0,2 mm'den fazla uzak. Hacim gerçek voksel boyutuyla hesaplanır; modelin çizimi daha az güvenilir olabilir | Uyarı |
| Hacim boyutu | 240 × 240 × 155 değil | Uyarı |
| Hazırlık uyarıları | Kalın kesit, eksik kesit, zayıf hizalama gibi. Hastane çekiminde | Uyarı ya da önemli |
| Eksik sekans | Vaka dört sekanstan azıyla analiz edildi | Uyarı |

Eksen sırası uyarı değildir: dosya hangi yönde kaydedilmiş olursa olsun, modelden önce eğitim düzenine (LPS) çevrilir ve maske dosyanın kendi düzenine geri döner. Eşikler `backend/quality.py` dosyasının başındadır.

## Vaka ekranı: görüntü

Radyolojik gösterim: hastanın sağı görüntünün solundadır.

| İşlem | Nasıl |
|---|---|
| Kesit değiştir | Fare tekerleği ya da soldaki dikey şerit |
| Konuma git | Tıkla; üç görünüm birlikte hareket eder |
| Kontrast | Sağ tık basılı sürükle ya da Oto / Dar / Geniş / Sıfırla |
| Maske | Kontur (çizgi), Dolgu, Kapalı |
| Tümörün en büyük kesiti | "En büyük kesit" |
| 3B | Yalnızca genel bakış içindir; ölçüm kesitlerde yapılır |

Soldaki şerit, tümörün hangi kesitlerde ne kadar yer kapladığını gösterir. Alt çubukta kesit numarası, konum (mm), imlecin altındaki bölge ve kontrast penceresi yazar.

**Ölç:** iki nokta arasına cetvel çizer; ölçülen çapların çizgilerini de gösterebilir. Cetveller kaydedilmez.

**Düzelt:** fırça ve silgiyle maskeyi düzeltirsin. Kaydedince bütün ölçümler yeni maskeden yeniden hesaplanır. Modelin kendi maskesi değişmez; "Model / Düzeltilmiş" ile ikisine de bakılır, "Modele dön" düzeltmeyi siler. Tabloda iki çizimin örtüşmesi (Dice) ve değişen hacim yazar.

### Klavye kısayolları

| Tuş | İşlem |
|---|---|
| `1` `2` `3` `4` | FLAIR, T1, T1ce, T2 |
| `A` `C` `S` | Aksiyel, koronal, sagital; yeniden basınca üçlü |
| `D` | 3B görünüm |
| `G` | En büyük kesit; değişim haritasında en çok değişen kesit |
| `H` | Değişim haritasını çıkar, aç, kapat |
| `B` | Haritada sağdaki görüntüyü önceki çekimle değiştir, geri al |
| `↑` `↓`, `PgUp` `PgDn`, `Home` `End` | Kesit değiştir (önce görüntüye tıkla) |
| `M` / `O` | Maskeyi gizle, göster / maske biçimi |
| `L` / `E` | Cetvel / maskeyi düzelt |
| `X`, `+` `−`, `Ctrl+Z` | Düzeltmede silgi, kalem çapı, geri al |
| `Esc` | Açık aracı kapat |
| `?` | Kısayol listesi |

Metin kutusuna yazarken kısayollar çalışmaz.

## Vaka ekranı: panel

- **Bulgular:** ölçümlerden sabit şablonla kurulan cümle. Yapay zekâ yazmaz; aynı ölçüm her zaman aynı cümleyi verir.
- **Ölçümler:** üç bölgenin hacmi, tüm tümörün ve kontrast tutan bölgenin çapı, taraf, orta hat, varsa ayrı odaklar ve çok küçük parçalar. Başlıkta sayıların modelden mi düzeltmeden mi geldiği yazar.
- **Radyolog değerlendirmesi:** Uygun / Kısmen / Hatalı ve not. Eski değerlendirmeler silinmez, listede kalır.
- **Takip:** aşağıda.
- **Hazırlık:** hastane çekiminden açılan vakada. Her sekansın kesit sayısı, en kalın kenarı ve referans sekansla uyumu; uyarılar; yapılan işlemler ve süreleri. Uyum, görüntülerin kenarlarının örtüşmesidir (1 tam örtüşme, 0,25'in altı kabul edilmez); doğruluk yüzdesi değildir.
- **Katmanlar:** bölgeleri tek tek aç, kapat; dolgu opaklığı.
- **Model kararsızlığı:** aşağıda.
- **Model:** test hastalarının tek tek Dice değerleri, ortalama ve %95 güven aralığı. Bunlar grup sonucudur, tek bir hastanın güveni değildir. Vaka açık değilken üst çubuktaki **Test Dice** düğmesi aynı sonuçları pencerede gösterir.
- **Çalışma bilgisi:** etiket, tarih, sonucun kaynağı (model özeti, sürüm) ve vakayı silme. Silme kalıcıdır; analiz sürerken yapılamaz.
- **PDF rapor oluştur:** rapor uyarıları, ölçümleri, en büyük kesiti, varsa karşılaştırmayı, model bilgisini, değerlendirmeyi ve imza satırını içerir. Kaydedilmemiş değerlendirme önce kaydedilir.
- **Dışa aktar:** aşağıda.

## Takip

Aynı hastanın iki çekimini **ölçümler üzerinden** karşılaştırır. Aynı etiketli daha eski bir çekim varsa karşılaştırma kendiliğinden yapılır; istersen listeden başka vaka seçersin. "Hizalamadan yan yana aç" iki çekimi olduğu gibi birlikte gösterir. Aynı etiketli, tarihli en az iki çekim varsa zaman çizelgesi çıkar.

Tümörün *nerede* büyüdüğünü ve küçüldüğünü aşağıdaki değişim haritası gösterir. RANO gibi bir yanıt kategorisi çıkarılmaz.

**Hangisi önceki?** İki tarih de varsa tarih karar verir. Biri eksikse seçtiğin vaka "önceki" sayılır. PDF aynı kuralı kullanır.

**Hesap:** değişim = sonraki − önceki; yüzde = değişim / önceki × 100. Önceki 0 ise yüzde yerine "yeni", ikisi de 0 ise "—" yazar. Düzeltilmiş vakada düzeltilmiş ölçüm kullanılır.

Karşılaştırmanın altında çıkabilecek uyarılar:

| Uyarı | Neden |
|---|---|
| En büyük odağın tarafı değişti | Yanlış hasta ya da farklı odak olabilir |
| Biri düzeltilmiş, biri model ölçümü | Farkın bir kısmı çizim yönteminden gelebilir |
| Farklı modeller | Farkın bir kısmı modelden gelebilir |
| Küçük fark | Tüm tümörde %25'ten, diğer bölgelerde %35'ten ya da 0,1 cm³'ten az |

Son satırdaki sınırlar klinik eşik değildir. Denediğimiz birkaç vakada model, aynı çekimin ayna görüntülerinde bu düzeyde farklı ölçtü; sınırlar oradan geldi.

### Değişim haritası

**Değişim haritası** düğmesi (`H`) önceki çekimi sonrakinin üzerine oturtur ve iki tümör çizimini karşılaştırır. Ölçtüğümüz sürede, dört çekirdekli bir bilgisayarda 20-24 saniye sürdü; bu sırada çalışmaya devam edebilirsin.

| Sınıf | Görünüşü | Anlamı |
|---|---|---|
| Küçülen | Mavi, çizgili, kesik kenar | Önceki çekimde işaretli, sonrakinde değil |
| Kalan | Soluk gri | İkisinde de işaretli |
| Büyüyen | Sarı, düz dolgu | Yalnızca sonrakinde işaretli |

Renkler, renk körlüğü benzetimleriyle (protan, deutan, tritan) denetlendi; sınıflar yalnız renkle değil desenle de ayrılır.

- Solda hizalanmış önceki çekim ve önceki tümörün sınırı, sağda sonraki çekim ve harita durur. İkisi birlikte gezer; imlecin yeri öteki görüntüde de işaretlenir.
- **Tüm tümör / Kontrast tutan** haritanın bölgesini değiştirir. Çekirdeğin sayıları panelde vardır, haritası yoktur.
- **Öncekini göster** (`B`) sağdaki görüntüyü aynı yerde önceki çekimle değiştirir.
- **3B** aynı üç sınıfı hacim olarak gösterir.
- **Yeni odak** düğmeleri, önceki tümöre değmeyen yeni parçalara götürür.

**Fark belirsizliğin altındaysa** ekran bunu en başta, sarı zeminde söyler. Belirsizlik, tümör yüzeyinde 1 mm'lik kenar payının hacmidir. Altında kalan fark hiç değişmemiş bir tümörde de çıkabilir; "değişmedi" demek de değildir. Üstündeki fark da kesin değildir: iki çizimi görüntü üzerinde kontrol et. Fark sınırı dörtte birden az aşıyorsa ekran bunu da sarı zeminde yazar; bu dörtte bir payı bir gösterim tercihidir, ölçülmüş bir eşik değildir.

**Harita çıkarılmayabilir.** İki çekim güvenilir biçimde üst üste gelmiyorsa (uyum 0,38'in altında) yanlış bir harita yerine neden yazılır. Bir çizim düzeltilirse eski harita geçersiz olur, yeniden istenir. Yöntem ve ölçümler: [`DEGISIM_HARITASI.md`](DEGISIM_HARITASI.md).

## Model kararsızlığı

"Kararsızlığı hesapla" modeli aynı çekimde dört kez çalıştırır: olduğu gibi ve üç eksende aynalanmış. Aynalanmış beyin yine aynı beyindir; çizimlerin ayrıldığı yerler görüntüde mor görünür. Bölge başına en az ve en çok hacim de yazar.

**Bu bir güven yüzdesi değildir.** Model dört görünümde de aynı hatayı yapabilir. Hesap, vakayı çizen model dosyasıyla yapılmak zorundadır ve normal analizden yaklaşık dört kat uzun sürer.

## Dışa aktarma

| Biçim | İçinde | Hasta kimliği |
|---|---|---|
| PDF | Rapor | Yazdığın etiket |
| JSON | Bütün ölçümler, kaynak bilgisi, değerlendirme | Yazdığın etiket |
| FHIR R4 | Hastane bilgi sistemleri için ölçümler | Vaka adı, etiket ve not yazılmaz |
| DICOM SEG | Çizim, özgün MR serisinin üzerinde | **Evet:** ad, numara, doğum tarihi |
| DICOM SR | Hacimler, yapısal rapor olarak; dayandığı SEG ile birlikte ZIP içinde | **Evet:** ad, numara, doğum tarihi |

DICOM çıktıları yalnızca DICOM'dan açılan vakada vardır. Özgün dosyalar saklanmadığı için aynı klasörü ya da ZIP'i yeniden seçmen gerekir; başka bir çekim seçilirse dosya üretilmez. Bu dosyaları paylaşmak hastanın MR'ını paylaşmak gibidir. **Hiçbir hastane sisteminde denenmedi.** Ayrıntı: [`HASTANE_BICIMLERI.md`](HASTANE_BICIMLERI.md).

## Ölçümler nasıl hesaplanıyor (`src/brats/analysis.py`)

- **Hacim:** bölgedeki voksel sayısı × bir vokselin hacmi. Bütün odakların toplamıdır.
- **Odak:** birbirine değen voksellerin oluşturduğu parça. 0,1 cm³ ve üstü listelenir; daha küçükler "çok küçük parça" olarak sayılır, toplam hacimden çıkarılmaz.
- **Çap:** en büyük odağın en geniş aksiyel kesitinde en uzun mesafe; kısa çap ona dik en uzun **kiriştir**. Kontrast tutan bölge için ayrıca ölçülür. RANO değerlendirmesi değildir.
- **Taraf ve orta hat:** beynin sol-sağ sınırlarının tam ortası orta hat kabul edilir. Bir odağın en az %5'i küçük taraftaysa "geçiyor" yazar. Kitle etkisi orta hattı kaydırabilir, bu yüzden "yaklaşık" yazar.

## Nasıl çalışıyor

```
Tarayıcı (frontend/)                 Sunucu (backend/)                    Model (src/brats/)
çekimi gönder  ──── POST /api/imports ▶ serileri ayır, sekansları tahmin et
eşleştirmeyi onayla  POST .../case ───▶ hazırla (src/prep), analiz ─────▶ predict_case → seg.nii.gz
her saniye sor ──── GET /api/cases/id ▶ durum ve adım                     analyze_segmentation → ölçüm
görüntüleri iste ── GET .../volumes/* ▶ NIfTI dosyaları
düzeltme ────────── PUT .../correction ▶ yeni maske, yeniden ölçüm
karşılaştır ─────── GET /api/compare ─▶ iki vakanın ölçümleri
değişim haritası ── POST /api/change ─▶ hizala ve karşılaştır (src/change)
rapor ───────────── GET .../report.pdf ▶ PDF
```

| Uç | Ne yapar |
|---|---|
| `GET /api/model` | Model, özeti ve varsa test sonuçları |
| `GET /api/cases` | Vaka listesi |
| `POST /api/imports` | Hastane dosyaları (`files`); seriler, tahminler |
| `GET /api/imports/{id}/preview/{seri}.png` | Serinin orta kesiti |
| `POST /api/imports/{id}/case` | Onaylanan eşleştirmeden vaka |
| `DELETE /api/imports/{id}` | Vazgeç, geçici kopyayı sil |
| `POST /api/cases` | Hazırlanmış dört dosya + isteğe bağlı `name`, `patient`, `study_date` (YYYY-AA-GG) |
| `POST /api/cases/sample` | Örnek hastayı açar |
| `POST /api/cases/demo` | `make_demo` ile üretilen sahte vakayı yükler |
| `GET`, `PATCH`, `DELETE /api/cases/{id}` | Oku; etiket ve tarihi değiştir; sil |
| `POST /api/cases/{id}/analyze` | Başarısız analizi yeniden dener |
| `POST /api/cases/{id}/stability` | Model kararsızlığını hesaplar |
| `PUT`, `DELETE /api/cases/{id}/correction` | Düzeltilmiş maskeyi kaydet; modele dön |
| `PUT /api/cases/{id}/review` | Değerlendirme (`ok`, `partial`, `wrong`) ve not |
| `GET /api/cases/{id}/volumes/{dosya}` | `flair`, `t1`, `t1ce`, `t2`, `seg`, `seg_corrected`, `stability` (`.nii.gz`) |
| `GET /api/cases/{id}/report.pdf?compare=<id>` | PDF rapor |
| `GET /api/cases/{id}/export.json` | Ölçümler, kaynak bilgisi, değerlendirme |
| `GET /api/cases/{id}/export.fhir.json` | FHIR R4 |
| `POST /api/cases/{id}/dicom` | Özgün dosyalar (`files`) + `format` (`seg`, `sr`) → DICOM dosyası |
| `POST /api/change` | `{earlier, later}`: değişim haritasını başlatır |
| `GET /api/change/{key}` | `running`, `done`, `refused`, `failed`; sonuç |
| `GET /api/change/{key}/volumes/{dosya}` | `change`, `change_et`, `earlier_aligned` (`.nii.gz`) |
| `GET /api/compare?a=<önceki>&b=<sonraki>` | Karşılaştırma |
| `GET /api/timeline?patient=<etiket>` | Hastanın çekimleri, tarih sırasıyla |

Her vaka `data/cases/<vaka no>/` altında bir klasördür; veritabanı yoktur. Dosya dosya anlatım: [`KOD_REHBERI.md`](KOD_REHBERI.md).

## Gizlilik

- Sunucu yalnızca `127.0.0.1` adresini dinler; ağdaki başka bilgisayarlar erişemez. Tarayıcıda açık başka bir sitenin istekleri de reddedilir.
- Program dışarıya istek yapmaz; yazı tipleri ve görüntüleyici kütüphanesi repodadır. Tek istisna ilk kurulumdaki paket indirmesidir.
- Ham hastane dosyaları vaka klasörüne kaydedilmez; geçici kopyaları silinir. Kafatası çıkarılmış görüntüler kalır.
- DICOM SEG ve SR dosyaları hastanın kimliğini taşır; ekran kaydetmeden önce bunu söyler.
- NIfTI başlığındaki serbest metin alanları (hasta adı olabilir) vaka klasörüne kaydedilmez. Hasta etiketine yazdığın metin ise kaydedilir ve rapora girer.
- Vakalar diskte şifresiz durur.

## Bilinen sınırlar

- Sekans tahmini yanılabilir; bu yüzden onaysız analiz başlamaz.
- Kalın kesitli çekimlerde kesitlerin arası tahmin edilir; küçük odak kaçabilir, hacim daha belirsizdir.
- Model yalnızca glioma vakalarıyla eğitildi. "Tümör işaretlenmedi" sonucu sağlıklı demek değildir.
- Hacim ölçümünün uzman maskesine göre hatası (cm³) henüz ölçülmedi.
- Dış veriyle ve klinik ortamda doğrulama yapılmadı.
- Değişim haritası iki çizimin farkıdır. Farkın nedenini (tedavi, ameliyat, yer değiştirme, farklı çizim) söylemez.
- DICOM ve FHIR çıktıları hiçbir hastane sisteminde denenmedi.
- Lob adı (frontal, temporal...) yoktur.
- Tek kullanıcı içindir; giriş ya da yetki yoktur.
