# Radyolog çalışma ekranı

Tarayıcıda açılan, tamamen bu bilgisayarda çalışan arayüz. Dört MR sekansını yüklersin, model tümör bölgelerini çizer, ekran bunu ölçüme ve düz cümleye çevirir. Çizimi radyolog kontrol eder ve gerekirse düzeltir.

> Tıbbi cihaz değildir. Araştırma ve eğitim amaçlıdır; çıktıları teşhis için kullanılamaz.

![Açılış ekranı](img/baslangic.png)

![Vaka ekranı](img/vaka.png)

![3B görünüm](img/3b.png)

*Görüntüler programla gelen örnek hastadandır: açılıştaki kesit gerçek bir açık veri çekimi, alttaki iki ekran ondan bilgisayarla üretilmiş yapay takip çekimi. Kaynak: Medical Segmentation Decathlon, Task01 (`BRATS_306`), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/deed.tr).*

## Çalıştırma

| Sistem | Nasıl |
|---|---|
| **Windows** | `NeuraScan-Baslat.bat` dosyasına çift tıkla |
| **Linux / macOS** | Terminalde `./baslat.sh` |
| **Elle** | `pip install -r requirements.txt`, sonra `python -m backend` |

Python 3.11 ya da daha yenisi gerekir. Başlatıcı ilk açılışta `.venv` klasöründe bir sanal ortam kurar ve paketleri indirir: internet gerekir ve birkaç dakika sürer. Sonraki açılışlarda internet gerekmez; paketler yalnızca `requirements.txt` değişirse yeniden yüklenir.

Tarayıcı kendiliğinden `http://127.0.0.1:8000` adresini açar. Durdurmak için siyah pencerede Ctrl+C. Port doluysa `python -m backend --port 8001` yaz. Tarayıcı açılmasın istersen `--no-browser` ekle. Program zaten çalışıyorsa ikinci kopya açılmaz, var olan sayfa gösterilir.

### Örnek hasta (model gerekmez)

Açılış ekranında **Örnek hastayı aç** düğmesine bas. Analizi hazır iki çekim gelir, model dosyası gerekmez:

- **Gerçek çekim (açık veri):** Medical Segmentation Decathlon, `BRATS_306`. Maske modelin kendi çizimidir.
- **Yapay takip çekimi:** gerçek değildir. İlk çekimin tümör bölgesi bilgisayarla küçültülmüştür, çünkü bu hastanın açık veride ikinci çekimi yoktur. Tedavi yanıtını göstermez.

Bu hasta modelin eğitim verisinde de bulunmuş olabilir. Örnek, aracın nasıl çalıştığını gösterir, ne kadar doğru olduğunu değil. Çalışma tarihleri temsilîdir. Görüntüler MIT değil **CC BY-SA 4.0** lisanslıdır; ayrıntı: [`backend/assets/sample/README.md`](../backend/assets/sample/README.md).

### Modeli bağlamak

`best_model.pt` dosyasını `models/` klasörüne koy ve sayfayı yenile. Model dosyası git'te yoktur.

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

## Yeni vaka

Dört dosyayı birlikte bırak; adında `flair`, `t1`, `t1ce`, `t2` geçen dosyalar kendiliğinden eşleşir (`_seg` dosyası atlanır). Girdi BraTS biçiminde hazırlanmış olmalı: birbirine hizalı, kafatası çıkarılmış, `.nii` ya da `.nii.gz`.

İsteğe bağlı üç bilgi: **hasta etiketi** (en fazla 80 karakter; hasta adı yerine bir kod yaz), **çalışma tarihi** ve **vaka adı**. Takip karşılaştırması ve zaman çizelgesi aynı etiketli çekimleri bulur. Etiket ve tarih sonradan *Çalışma bilgisi* bölümünden değişir.

Analiz sürerken ekran hangi adımda olduğunu yazar: sırada, hazırlık, model, ölçüm. Sayfayı kapatsan da analiz sürer. Başarısız bir analiz **Yeniden dene** ile, dosyaları tekrar yüklemeden başlatılabilir. Program analiz sırasında kapanırsa vaka sonraki açılışta "yarıda kaldı" olarak işaretlenir.

### Reddedilen girdiler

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
| `G` | En büyük kesit |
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
- **Katmanlar:** bölgeleri tek tek aç, kapat; dolgu opaklığı.
- **Model kararsızlığı:** aşağıda.
- **Model:** test hastalarının tek tek Dice değerleri, ortalama ve %95 güven aralığı. Bunlar grup sonucudur, bu hastanın güveni değildir.
- **Çalışma bilgisi:** etiket, tarih, sonucun kaynağı (model özeti, sürüm) ve vakayı silme. Silme kalıcıdır; analiz sürerken yapılamaz.
- **PDF rapor oluştur / JSON indir:** rapor uyarıları, ölçümleri, en büyük kesiti, varsa karşılaştırmayı, model bilgisini, değerlendirmeyi ve imza satırını içerir. Kaydedilmemiş değerlendirme önce kaydedilir.

## Takip

Aynı hastanın iki çekimini **ölçümler üzerinden** karşılaştırır. Aynı etiketli daha eski bir çekim varsa karşılaştırma kendiliğinden yapılır; istersen listeden başka vaka seçersin. "Yan yana aç" iki çekimi birlikte gösterir. Aynı etiketli, tarihli en az iki çekim varsa zaman çizelgesi çıkar.

> **İki çekim birbirine hizalanmaz (registrasyon yok).** Ekran tümörün *nerede* büyüdüğünü ya da küçüldüğünü söylemez. RANO gibi bir yanıt kategorisi de çıkarılmaz.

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

## Model kararsızlığı

"Kararsızlığı hesapla" modeli aynı çekimde dört kez çalıştırır: olduğu gibi ve üç eksende aynalanmış. Aynalanmış beyin yine aynı beyindir; çizimlerin ayrıldığı yerler görüntüde mor görünür. Bölge başına en az ve en çok hacim de yazar.

**Bu bir güven yüzdesi değildir.** Model dört görünümde de aynı hatayı yapabilir. Hesap, vakayı çizen model dosyasıyla yapılmak zorundadır ve normal analizden yaklaşık dört kat uzun sürer.

## Ölçümler nasıl hesaplanıyor (`src/brats/analysis.py`)

- **Hacim:** bölgedeki voksel sayısı × bir vokselin hacmi. Bütün odakların toplamıdır.
- **Odak:** birbirine değen voksellerin oluşturduğu parça. 0,1 cm³ ve üstü listelenir; daha küçükler "çok küçük parça" olarak sayılır, toplam hacimden çıkarılmaz.
- **Çap:** en büyük odağın en geniş aksiyel kesitinde en uzun mesafe; kısa çap ona dik en uzun **kiriştir**. Kontrast tutan bölge için ayrıca ölçülür. RANO değerlendirmesi değildir.
- **Taraf ve orta hat:** beynin sol-sağ sınırlarının tam ortası orta hat kabul edilir. Bir odağın en az %5'i küçük taraftaysa "geçiyor" yazar. Kitle etkisi orta hattı kaydırabilir, bu yüzden "yaklaşık" yazar.

## Nasıl çalışıyor

```
Tarayıcı (frontend/)                 Sunucu (backend/)                    Model (src/brats/)
4 dosya yükle  ──── POST /api/cases ─▶ doğrula, klasöre yaz, analiz ────▶ predict_case → seg.nii.gz
her saniye sor ──── GET /api/cases/id ▶ durum ve adım                     analyze_segmentation → ölçüm
görüntüleri iste ── GET .../volumes/* ▶ NIfTI dosyaları
düzeltme ────────── PUT .../correction ▶ yeni maske, yeniden ölçüm
karşılaştır ─────── GET /api/compare ─▶ iki vakanın ölçümleri
rapor ───────────── GET .../report.pdf ▶ PDF
```

| Uç | Ne yapar |
|---|---|
| `GET /api/model` | Model, özeti ve varsa test sonuçları |
| `GET /api/cases` | Vaka listesi |
| `POST /api/cases` | Dört dosya + isteğe bağlı `name`, `patient`, `study_date` (YYYY-AA-GG) |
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
| `GET /api/compare?a=<önceki>&b=<sonraki>` | Karşılaştırma |
| `GET /api/timeline?patient=<etiket>` | Hastanın çekimleri, tarih sırasıyla |

Her vaka `data/cases/<vaka no>/` altında bir klasördür; veritabanı yoktur. Dosya dosya anlatım: [`KOD_REHBERI.md`](KOD_REHBERI.md).

## Gizlilik

- Sunucu yalnızca `127.0.0.1` adresini dinler; ağdaki başka bilgisayarlar erişemez. Tarayıcıda açık başka bir sitenin istekleri de reddedilir.
- Program dışarıya istek yapmaz; yazı tipleri ve görüntüleyici kütüphanesi repodadır. Tek istisna ilk kurulumdaki paket indirmesidir.
- NIfTI başlığındaki serbest metin alanları (hasta adı olabilir) vaka klasörüne kaydedilmez. Hasta etiketine yazdığın metin ise kaydedilir ve rapora girer.
- Vakalar diskte şifresiz durur.

## Bilinen sınırlar

- DICOM okunmaz; girdi BraTS biçiminde NIfTI olmalı. Hizalama ve kafatası çıkarma yoktur.
- Model yalnızca glioma vakalarıyla eğitildi. "Tümör işaretlenmedi" sonucu sağlıklı demek değildir.
- Hacim ölçümünün uzman maskesine göre hatası (cm³) henüz ölçülmedi.
- Dış veriyle ve klinik ortamda doğrulama yapılmadı.
- Takip karşılaştırması çekimleri hizalamaz; değişimin yerini göstermez.
- Lob adı (frontal, temporal...) yoktur.
- Tek kullanıcı içindir; giriş ya da yetki yoktur.
