# Radyolog çalışma ekranı

Tarayıcıda açılan, tamamen bu bilgisayarda çalışan arayüz. Dört MR sekansını yüklersin, model tümör bölgelerini çizer, ekran bunu ölçüme ve düz cümleye çevirir.

> Tıbbi cihaz değildir. Araştırma ve eğitim amaçlıdır; çıktıları teşhis için kullanılamaz.

![Çalışma ekranı](img/arayuz.png)

*Görüntüdeki vaka sahte veridir ve demo modelle analiz edilmiştir.*

## Çalıştırma

```bash
pip install -r requirements.txt
python -m backend
```

Tarayıcı kendiliğinden `http://127.0.0.1:8000` adresini açar. Durdurmak için terminalde Ctrl+C. Node ya da derleme adımı yoktur.

### Henüz eğitilmiş modelin yokken denemek

```bash
python -m backend.make_demo
```

Birkaç dakika sürer. Sahte veriyle küçük bir **demo model** (`models/demo_model.pt`) ve bir örnek vaka üretir. Arayüzde "Örnek vakayı aç" düğmesi belirir. Demo modelin sonuçlarının hiçbir tıbbi anlamı yoktur; arayüz ve PDF bunu kırmızı uyarıyla belirtir. Demo model küçük sahte hacimlerle eğitildiği için gerçek boyutlu bir çekimde anlamsız maske üretir; bu beklenen bir durumdur.

### Kendi modelini bağlamak

Kaggle'dan indirdiğin dosyaları `models/` klasörüne koy:

| Dosya | Ne işe yarar |
|---|---|
| `models/best_model.pt` | Eğitilmiş model. Varsa demo modelin yerine bu kullanılır. |
| `models/test_summary.json` | Test hastalarındaki Dice ve HD95 sonuçları (`eval/test_summary.json`). Koyarsan sağ üstte ve raporda görünür. HD95, dosyada varsa Dice'ın yanında "HD95 (mm)" olarak çıkar (sağ üstteki etiketin üzerine gelince ve Model bölümünde). |

Sayfayı yenilemen yeterli; kodda değişiklik gerekmez. Başka bir yoldaki modeli kullanmak için `NEURASCAN_MODEL` ortam değişkenini o dosyaya ayarla.

Ekran kartı (CUDA) varsa analiz saniyeler sürer. Yoksa işlemcide çalışır; tam boyutlu bir çekimde birkaç dakika bekleyebilirsin.

## Ekranda ne var

**Yeni vaka.** Dört dosyayı birlikte bırak; dosya adındaki `flair`, `t1`, `t1ce`, `t2` ifadesine göre kendiliğinden eşleşir (`_seg` dosyası atlanır). Girdi BraTS biçiminde hazırlanmış olmalı: hizalanmış, kafatası çıkarılmış, `.nii` ya da `.nii.gz`.

İsteğe bağlı iki bilgi daha girebilirsin: **hasta etiketi** (serbest metin, en fazla 80 karakter; hasta adı yerine bir kod kullan) ve **çalışma tarihi** (çekimin yapıldığı gün). İkisi de sonradan panelin altındaki *Çalışma bilgisi* bölümünden değiştirilebilir. Karşılaştırma bu iki bilgiyle aynı hastanın çekimlerini bulur ve aradaki gün sayısını hesaplar.

Üstteki vaka listesinde her vaka `hasta etiketi · çalışma tarihi · vaka adı` olarak görünür. Tarih girilmemişse yerine yükleme zamanı yazar.

**Girdi uyarıları.** Yükleme sırasında dosyalar kontrol edilir. Okunamayan dosya, 3 boyutlu olmayan hacim ya da dört sekansın boyutlarının farklı olması yine *hata*dır ve vaka oluşmaz. Aşağıdakiler ise *uyarı*dır: analiz yapılır, ama panelin en üstünde sarı bir kutuda ve PDF'te yazılır.

| Uyarı | Ne zaman | Önem |
|---|---|---|
| Konum bilgisi farklı | Boyutlar aynı ama sekansların affine matrisi farklı: sekanslar birbirine hizalanmamış olabilir. Model dört sekansı voksel voksel üst üste koyduğu için sonuç büyük olasılıkla yanlıştır. | Önemli |
| Boş sekans | Bir sekanstaki bütün değerler sıfır. | Önemli |
| Neredeyse sabit sekans | Değerlerin yayılımı ortalamanın %1'inden az (standart sapma / ortalama < 0,01). Yanlış ya da bozuk dosya. | Önemli |
| Voksel boyutu | Bir kenar 1 mm'den 0,2 mm'den fazla uzak (ör. 5 mm kesit kalınlığı). Hacimler gerçek voksel boyutuyla hesaplandığı için doğrudur; modelin çizimi daha az güvenilir olabilir. | Uyarı |
| Hacim boyutu | 240 × 240 × 155 değil. Girdi BraTS biçiminde hazırlanmamış olabilir. | Uyarı |
| Yönelim | Eksen kodları LPS değil (BraTS dosyaları LPS). Model görüntüyü yeniden yönlendirmeden okur. | Uyarı |

Eşikler `backend/quality.py` dosyasının başındadır. Aynı uyarı birden çok sekansta varsa tek satırda toplanır. Bu özellikten önce oluşturulmuş vakalarda uyarı listesi boştur (dosyalar yeniden kontrol edilmez).

Not: demo vaka ve testlerdeki sahte veriler 64³ ve 32³ boyutundadır; bu yüzden "hacim boyutu" uyarısı görünür. Bu doğru bir uyarıdır.

**Görüntüleyici (sol).** Solda büyük aksiyel, sağda koronal ve sagital. Radyolojik gösterim: hastanın sağı görüntünün solunda.

| İşlem | Nasıl |
|---|---|
| Kesit değiştir | Fare tekerleği |
| Konuma git | Tıkla (üç görünüm birlikte hareket eder) |
| Parlaklık/kontrast | Sağ tık basılı sürükle |
| Sekans değiştir | FLAIR / T1 / T1ce / T2 (aynı kesitte kalır) |
| Tek görünüm | Aksiyel / Koronal / Sagital |
| Tümörün en büyük kesiti | "En büyük kesite git" |

Alt çubukta kesit numarası, konum (mm) ve imlecin üzerinde olduğu bölgenin adı yazar.

**Klavye kısayolları.** <kbd>?</kbd> tuşu (ya da alt çubuktaki "Kısayollar") listeyi açar.

| Tuş | İşlem |
|---|---|
| `1` `2` `3` `4` | FLAIR · T1 · T1ce · T2 |
| `A` `C` `S` | Aksiyel · Koronal · Sagital tek görünüm. Aynı tuşa tekrar basınca üçlü görünüme döner. |
| `M` | Maskeyi tümüyle gizle / göster (katman kutuları değişmez) |
| `G` | Tümörün en büyük kesitine git |
| `?` | Kısayol listesini aç / kapat |

Bir metin kutusuna, tarih alanına ya da açılır listeye yazarken kısayollar çalışmaz. Görüntüleyici kütüphanesinin (NiiVue) görünüm ve kesme düzlemi tuşları (V, C, P) kapatıldı; M ve ? tuşlarını NiiVue'dan önce biz yakalarız, böylece sağ tık sürükleme hep kontrast olarak kalır.

**Panel (sağ).**

- *Bulgu özeti:* Ölçümlerden sabit şablonla kurulan cümle. Yapay zekâ yazmaz; aynı ölçüm her zaman aynı cümleyi verir.
- *Girdi uyarıları:* Yalnızca uyarı varsa görünür (sarı). Yukarıdaki tabloya bak.
- *Ölçümler:* Üç bölgenin hacmi (cm³), tümörün bileşimini gösteren renkli çubuk, en geniş aksiyel çap ve dikine çapı (mm), taraf ve orta hat.
- *Önceki çalışmayla karşılaştır:* Aşağıdaki "Takip karşılaştırması" bölümüne bak.
- *Katmanlar:* Her bölgeyi ayrı ayrı aç/kapa, maskenin opaklığını ayarla. Maskeyi kapatıp altındaki görüntüye bakmak sınırı doğrulamanın en hızlı yoludur.
- *Model:* Hangi model, kaç epoch, test Dice değerleri ve ortalama HD95 (ölçülmüşse) ve modelin sınırı.
- *Radyolog değerlendirmesi:* Uygun / Kısmen / Hatalı ve not. Vakayla birlikte kaydedilir, rapora girer.
- *Çalışma bilgisi:* Hasta etiketi ve çalışma tarihi; "Bilgiyi kaydet" ile değişir.
- *PDF rapor:* Hasta etiketi ve tarih, girdi uyarıları, özet, ölçümler, (açıksa) karşılaştırma, en büyük kesitin maskeli ve maskesiz görüntüsü, model bilgisi, değerlendirme.
- *Vakayı sil:* Onay penceresinden sonra vaka klasörünü (dört sekans, maske, ölçümler, değerlendirme) kalıcı olarak siler. Analiz sürerken silinemez. Başarısız analiz ekranında da "Bu vakayı sil" düğmesi vardır.

## Takip karşılaştırması

Aynı hastanın iki çekimini **ölçümler üzerinden** karşılaştırır. Vaka ekranındaki listeden diğer çekimi seç ve "Karşılaştır"a bas. Liste yalnızca analizi tamamlanmış vakaları gösterir: aynı hasta etiketine sahip olanlar en üstte, en yeni tarih önce. Bu vakadan daha eski tarihli aynı hasta çekimi varsa o kendiliğinden seçilir.

> **İki çekim birbirine hizalanmaz (registrasyon yok).** Her çekim kendi başına ölçülür, sonra sayılar yan yana konur. Ekran tümörün *nerede* büyüdüğünü ya da küçüldüğünü söylemez. RANO gibi bir yanıt kategorisi de çıkarılmaz; yalnızca ölçülen sayılar gösterilir.

**Hangisi önceki?** İki vakanın da tarihi varsa tarihler karar verir. Tarihlerden biri eksikse seçtiğin diğer vaka "önceki", açık olan vaka "sonraki" sayılır. PDF de aynı kuralı kullanır.

**Gösterilenler:**

| Satır | Hesap |
|---|---|
| Önceki / Sonraki | Her çekimdeki hacim (cm³) |
| Değişim | sonraki − önceki (cm³) |
| % | (sonraki − önceki) / önceki × 100, tam sayıya yuvarlanır |
| Aksiyel çap | En geniş aksiyel çap (uzun × kısa, mm); değişim sütununda uzun çaptaki fark |
| Gün | sonraki tarih − önceki tarih; tarihlerden biri yoksa yazılmaz |

**Sıfır taban:** Önceki çekimde bir bölge hiç işaretlenmemişse (0 cm³) yüzde hesaplanamaz. O satırda yüzde yerine **"yeni"** yazar (API'de `percent: null`, `note: "yeni"`). İki çekimde de sıfırsa "—" yazar ve cümlede "iki çalışmada da işaretlenmedi" denir (`note: "yok"`).

**Cümle:** Yalnızca bu sayılardan sabit şablonla kurulur, ör. *"Önceki çalışmaya göre (42 gün) tüm tümör hacmi 12,3 → 9,8 cm³ (−%20); çekirdek 5,0 → 4,1 cm³ (−%18); kontrast tutan 0,0 → 0,7 cm³ (yeni). En geniş aksiyel çap 40 × 30 → 35 × 28 mm."*

İki çekim farklı model dosyalarıyla analiz edildiyse ekran ve PDF bunu ayrıca yazar: farkın bir kısmı modelden gelebilir.

"Rapora ekle" işaretliyken "PDF rapor oluştur" karşılaştırma bölümünü de rapora koyar.

## Ölçümler nasıl hesaplanıyor (`src/brats/analysis.py`)

- **Hacim:** bölgedeki voksel sayısı × bir vokselin hacmi.
- **Çaplar:** Tüm tümörün en geniş alan kapladığı aksiyel kesit bulunur. O kesitte sınır pikselleri arasındaki en uzun mesafe "uzun çap"tır; ona dik yöndeki genişlik "kısa çap"tır.
- **Taraf ve orta hat:** Beynin sol-sağ sınırlarının tam ortası orta hat kabul edilir; tümör voksellerinin çoğu hangi taraftaysa o taraf yazılır. Küçük taraftaki pay %5'i geçerse "orta hattı geçiyor" denir. Bu kaba bir yaklaşımdır (kitle etkisiyle orta hat kayabilir), o yüzden ekranda "yaklaşık" yazar.

Eski arayüzdeki "güven %" ve "şiddet" skorları kaldırıldı: ikisi de ölçülmüş bir şeye dayanmıyordu.

## Nasıl çalışıyor

```
Tarayıcı (frontend/)                 Sunucu (backend/)                  Model (src/brats/)
────────────────────                 ─────────────────                  ──────────────────
4 dosya yükle  ───── POST /api/cases ─▶ doğrula, klasöre yaz
                                        arka planda analiz başlat ────▶ predict_case → seg.nii.gz
her saniye sor ───── GET /api/cases/id ─▶ durum: running / done         analyze_segmentation → ölçümler
görüntüleri iste ─── GET .../volumes/* ─▶ NIfTI dosyaları
NiiVue ile çiz
değerlendirme ────── PUT .../review ───▶ case.json'a yaz
hasta/tarih ──────── PATCH /api/cases/id ▶ case.json'a yaz
karşılaştır ──────── GET /api/compare ──▶ iki vakanın ölçümleri yan yana
rapor ────────────── GET .../report.pdf ▶ PDF üret (?compare=<id> ile karşılaştırmalı)
sil ──────────────── DELETE /api/cases/id ▶ klasörü sil
```

API uçları:

| Uç | Ne yapar |
|---|---|
| `POST /api/cases` | Dört dosya + isteğe bağlı `name`, `patient`, `study_date` (YYYY-AA-GG). Geçersiz tarih 400. |
| `PATCH /api/cases/{id}` | JSON: `{"patient": "...", "study_date": "2026-02-21"}`. Yalnızca gönderilen alan değişir; `""` ya da `null` alanı temizler. Geçersiz tarih ya da 80 karakterden uzun etiket 400, bilinmeyen alan 422. |
| `GET /api/compare?a=<önceki>&b=<sonraki>` | İki vakanın karşılaştırması. Vakalardan biri tamamlanmamışsa, ikisi aynıysa ya da `a`'nın tarihi `b`'den yeniyse 400. |
| `GET /api/cases/{id}/report.pdf?compare=<id>` | Karşılaştırma bölümlü rapor. |
| `DELETE /api/cases/{id}` | Vakayı siler (204). Analiz sırada ya da çalışıyorsa 409. |

Her vaka `data/cases/<vaka no>/` altında bir klasördür: dört sekans, `seg.nii.gz` ve her şeyin kaydı olan `case.json`. Veritabanı yoktur; klasörü silmek vakayı siler.

`case.json` yeni alanlar içerir: `patient`, `study_date`, `warnings`. Eski vakaların dosyalarında bu alanlar yoktur; okunurken boş değerle (`null`, `[]`) tamamlanır, dosya elle değiştirilmez.

Silme güvenliği: vaka numarası yalnızca küçük harf, rakam ve tire içerebilir (`/` ya da `..` olamaz); sembolik bağlantı izlenmez; klasör önce `.silinen-<no>` adına taşınır, sonra silinir, böylece yarım silinmiş bir vaka listede görünmez. Analiz sırada ya da çalışıyorsa silme reddedilir. Bu "meşgul" bilgisi sunucunun belleğindedir: sunucu analiz sırasında kapatılırsa `case.json`'da "running" kalır ve böyle bir vaka silinebilir.

| Dosya | Görevi |
|---|---|
| `backend/app.py` | HTTP uçları ve statik dosyalar |
| `backend/cases.py` | Vaka klasörleri, yükleme doğrulaması, hasta/tarih bilgisi, silme, analiz işi |
| `backend/quality.py` | Yüklemede girdi uyarıları (voksel boyutu, yönelim, hizalama, boş sekans) |
| `backend/compare.py` | İki vakanın ölçümlerini karşılaştırma ve şablon cümle |
| `backend/model_info.py` | Hangi modelin kullanılacağı ve arayüze ne söyleneceği |
| `backend/report.py` | PDF rapor |
| `backend/make_demo.py` | Demo model ve örnek vaka |
| `frontend/index.html`, `app.css`, `app.js` | Arayüzün tamamı (düz HTML/CSS/JS) |
| `frontend/vendor/niivue.js` | NIfTI görüntüleyici kütüphanesi (yerel kopya) |

Sunucu yalnızca `127.0.0.1` adresini dinler; ağdaki başka bilgisayarlar erişemez. Arayüz dışarıya hiçbir istek yapmaz: yazı tipleri ve görüntüleyici kütüphanesi repoda durur.

## Bilinen sınırlar

- Ham DICOM okunmaz; girdi BraTS biçiminde hazırlanmış NIfTI olmalı.
- Lob adı (frontal, temporal...) yok.
- Takip karşılaştırması iki çekimi hizalamaz; yalnızca ölçümleri karşılaştırır. Değişimin yeri gösterilmez, yanıt kategorisi verilmez.
- Girdi uyarıları yalnızca yüklemede hesaplanır; eski vakalar için geriye dönük çalışmaz.
- Maske elle düzeltilemez; radyolog yalnızca değerlendirme ve not bırakır.
- Tek kullanıcı içindir; giriş ya da yetki yoktur.
