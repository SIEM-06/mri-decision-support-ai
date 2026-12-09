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
| `models/test_summary.json` | Test hastalarındaki Dice sonuçları (`eval/test_summary.json`). Koyarsan sağ üstte ve raporda görünür. |

Sayfayı yenilemen yeterli; kodda değişiklik gerekmez. Başka bir yoldaki modeli kullanmak için `NEURASCAN_MODEL` ortam değişkenini o dosyaya ayarla.

Ekran kartı (CUDA) varsa analiz saniyeler sürer. Yoksa işlemcide çalışır; tam boyutlu bir çekimde birkaç dakika bekleyebilirsin.

## Ekranda ne var

**Yeni vaka.** Dört dosyayı birlikte bırak; dosya adındaki `flair`, `t1`, `t1ce`, `t2` ifadesine göre kendiliğinden eşleşir (`_seg` dosyası atlanır). Girdi BraTS biçiminde hazırlanmış olmalı: hizalanmış, kafatası çıkarılmış, `.nii` ya da `.nii.gz`.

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

**Panel (sağ).**

- *Bulgu özeti:* Ölçümlerden sabit şablonla kurulan cümle. Yapay zekâ yazmaz; aynı ölçüm her zaman aynı cümleyi verir.
- *Ölçümler:* Üç bölgenin hacmi (cm³), tümörün bileşimini gösteren renkli çubuk, en geniş aksiyel çap ve dikine çapı (mm), taraf ve orta hat.
- *Katmanlar:* Her bölgeyi ayrı ayrı aç/kapa, maskenin opaklığını ayarla. Maskeyi kapatıp altındaki görüntüye bakmak sınırı doğrulamanın en hızlı yoludur.
- *Model:* Hangi model, kaç epoch, test Dice değerleri (ölçülmüşse) ve modelin sınırı.
- *Radyolog değerlendirmesi:* Uygun / Kısmen / Hatalı ve not. Vakayla birlikte kaydedilir, rapora girer.
- *PDF rapor:* Özet, ölçümler, en büyük kesitin maskeli ve maskesiz görüntüsü, model bilgisi, değerlendirme.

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
rapor ────────────── GET .../report.pdf ▶ PDF üret
```

Her vaka `data/cases/<vaka no>/` altında bir klasördür: dört sekans, `seg.nii.gz` ve her şeyin kaydı olan `case.json`. Veritabanı yoktur; klasörü silmek vakayı siler.

| Dosya | Görevi |
|---|---|
| `backend/app.py` | HTTP uçları ve statik dosyalar |
| `backend/cases.py` | Vaka klasörleri, yükleme doğrulaması, analiz işi |
| `backend/model_info.py` | Hangi modelin kullanılacağı ve arayüze ne söyleneceği |
| `backend/report.py` | PDF rapor |
| `backend/make_demo.py` | Demo model ve örnek vaka |
| `frontend/index.html`, `app.css`, `app.js` | Arayüzün tamamı (düz HTML/CSS/JS) |
| `frontend/vendor/niivue.js` | NIfTI görüntüleyici kütüphanesi (yerel kopya) |

Sunucu yalnızca `127.0.0.1` adresini dinler; ağdaki başka bilgisayarlar erişemez. Arayüz dışarıya hiçbir istek yapmaz: yazı tipleri ve görüntüleyici kütüphanesi repoda durur.

## Bilinen sınırlar

- Ham DICOM okunmaz; girdi BraTS biçiminde hazırlanmış NIfTI olmalı.
- Lob adı (frontal, temporal...) ve iki tarih arası karşılaştırma yok.
- Maske elle düzeltilemez; radyolog yalnızca değerlendirme ve not bırakır.
- Tek kullanıcı içindir; giriş ya da yetki yoktur.
