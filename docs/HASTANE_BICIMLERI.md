# Hastane biçimleri: FHIR, DICOM SEG ve DICOM SR

NeuraScan bir vakanın sonucunu, hastane yazılımlarının okuduğu üç standart biçimde yazabilir. Bu belge her dosyanın ne
olduğunu, nasıl kullanılabileceğini ve **neyin denenip neyin denenmediğini** anlatır.

> Hiçbir gerçek PACS, HBYS, RIS ya da FHIR sunucusuna bağlanılmadı. Dosyalar standarda göre denetlendi; belirli bir
> hastane sisteminin onları kabul edeceği denenmeden bilinemez. Program tıbbi cihaz değildir, sonuçlar imzasızdır.

## Kısaca

| Dosya | İçinde ne var | Kim okur | Hasta kimliği |
|---|---|---|---|
| FHIR R4 (`.json`) | Hacimler, çaplar, odak sayısı, model bilgisi, radyolog kararı | Bilgi sistemleri (HBYS, araştırma veritabanı) | **Yok** |
| DICOM SEG (`.dcm`) | Tümör çizimi: nekrotik çekirdek, ödem, kontrast tutan bölge | PACS ve DICOM görüntüleyiciler | **Var** (kaynak MR'dan) |
| DICOM SR (`.zip`: SR ve bağlı olduğu SEG) | Hacimler, SEG'deki çizime bağlı olarak | PACS ve yapısal rapor okuyan yazılımlar | **Var** (kaynak MR'dan) |

Üçü de önce radyoloğun düzeltmesini kullanır; düzeltme yoksa modelin çizimini. Radyolog kararı başka bir çizim için
verilmişse (örneğin karardan sonra çizim düzeltildiyse) dosyada bu açıkça yazar. Örnek vaka ve demo modeli de işaretlenir.

## FHIR R4

FHIR, hastane yazılımlarının veri alışverişi için kullandığı standarttır. Dosya tek bir pakettir (`Bundle`, türü
`collection`): hasta, MR çalışması, cihaz (yazılım ve modelin SHA-256 özeti), ölçümler ve bunları toplayan ön rapor.

- **Durum hiçbir zaman "kesin" değil:** raporda "kısmi, doğrulanmamış" (`partial`), tek tek ölçümlerde "ara, doğrulanmamış"
  (`preliminary`; R4'te ölçümler için `partial` diye bir durum yoktur). İmza hastanenin kendi sisteminde atılır, NeuraScan imzalamaz.
- **Kimlik:** Vaka adı, hasta etiketi ve değerlendirme notu serbest metindir, içine ad yazılmış olabilir. Bu yüzden
  aktarılmazlar; yalnızca "not yazılmış" bilgisi geçer. Hasta, vakaya özgü rastgele görünümlü bir kodla gösterilir. İki
  çekimin aynı hastaya ait görünmesi isteniyorsa hastanenin takma kodu **ayrıca** verilmelidir. Çekim tarihi dosyada vardır.
- **DICOM çalışma numarası** (Study Instance UID) hastanenin arşivindeki hastayı gösterir, bu yüzden varsayılan olarak yazılmaz.
- **Kimlik numaraları sabittir:** Aynı vaka yeniden aktarılırsa, düzeltmeden sonra bile, kaynaklar aynı numarayı taşır.
  Alan sistem eski kaydı yenisiyle değiştirebilir.
- **Kodlar:** Yalnızca sahibinin sayfasından doğrulanan kodlar kullanıldı. Hacim ve çap adları ile raporun türü için
  uygun ve doğrulanmış kod olmadığından bunlar düz metindir. Alan sistem bunları kendi kodlarına eşlemelidir.
- `collection` paketi bir FHIR sunucusuna olduğu gibi "işlem" (`transaction`) diye gönderilemez; aktarımı yapan
  yazılımın kaynakları tek tek kaydetmesi gerekir.

## DICOM SEG

Çizimin, özgün MR serisinin üzerine oturan halidir. Her kare hangi MR kesitine ait olduğunu adıyla söyler. Üç bölge her
zaman aynı sıradadır: 1 nekrotik çekirdek, 2 ödem, 3 kontrast tutan tümör. Yeni modelde (3.2) 2 numara kontrast tutmayan tümörü de içerir. Bölge adları her hastanede okunabilsin diye İngilizcedir.

- Çizim özgün serinin ızgarasında olmalıdır. Konumu, boyutu ya da kesit sayısı uymuyorsa dosya **üretilmez**.
- Çizim modelinse `AUTOMATIC`, radyolog düzelttiyse `SEMIAUTOMATIC` yazar. Modelin SHA-256 özeti "Algorithm Version" alanındadır.
- Özgün kesitler genellikle ekrandaki 1 mm'lik ölçüm ızgarasından kalındır. Bu nedenle SEG üzerinden yeniden hesaplanan
  hacim, ekrandaki hacimden farklı çıkabilir.
- Hiç işaretli bölge yoksa SEG üretilmez.
- Çok kareli (enhanced) MR dosyaları henüz desteklenmiyor; program bunu söyler.

## DICOM SR

Hacimleri DICOM'un ölçüm raporu şablonuyla (TID 1500) yazar ve her bölgeyi SEG'deki karşılığına bağlar. Önce SEG
üretilmelidir. Hacimler ekrandaki ve PDF'teki hacimlerle aynıdır, SEG'den yeniden sayılmaz. Belge "eksik, ön, doğrulanmamış"
(`PARTIAL`, `PRELIMINARY`, `UNVERIFIED`) olarak işaretlidir. SEG çizimin eski bir sürümüne aitse SR üretilmez.

## DICOM dosyalarında hasta kimliği

DICOM'da çizim dosyası özgün çekimle aynı hastaya ve çalışmaya ait olmak zorundadır, yoksa PACS onu dosyalayamaz. Bu
yüzden SEG ve SR, kaynak MR'daki hasta adını, numarasını, doğum tarihini ve çalışma bilgisini **aynen taşır**.

- Dosya yalnızca kullanıcı isteyince yazılır. Bu kural arayüzde de korunmalıdır: kimlik taşıdığı kaydetmeden önce söylenmelidir.
- Yalnızca kullanıcının seçtiği yere yazılır. Program kopya, önbellek ya da kayıt tutmaz; hata olursa yarım dosya silinir.
- Kaynak seri anonimse çıktı da anonimdir. NeuraScan kimlik **silmez**: kaynakta ad varsa dosyada da vardır.
- Bu dosyayı paylaşmak, hastanın MR'ını paylaşmak gibidir.

## Özgün çekim neden yeniden seçiliyor?

NeuraScan özgün DICOM'u saklamaz. SEG ya da SR istenince kullanıcı vakanın çekimini yeniden seçer; dosyalar geçici
klasörde durur, çıktı hazırlanınca silinir. Hazır (hizalanmış) dosyalardan açılan vakalarda
çalışmaz, çünkü çizimin özgün çekimdeki yeri bilinmez. Yanlış çekime çizim yazmamak için iki denetim yapılır:

1. **Konum:** serinin boyutu, aralığı ve uzaydaki yeri vakanın ölçüldüğü seriyle aynı olmalı.
2. **Görüntü:** seri yeniden 1 mm ızgaraya yazılır ve gri değerleri vakanınkiyle karşılaştırılır (benzerlik en az 0,98).

> **Bu denetimler hastanın kimliğini kanıtlamaz.** Ad ve numara vakada saklanmadığı için karşılaştırılamaz. Aynı görüntü yanlış
> bir adla dışa aktarılmışsa dosya da o adı taşır. Hasta adını göndermeden önce kullanıcı kontrol etmelidir.

SR tek başına verilmez: SEG'e numarasıyla bağlıdır, bu yüzden ikisi aynı ZIP'te gelir ve **birlikte** yüklenmelidir. Daha önce
ayrı indirilen SEG'in numarası başkadır; SR ona bağlı değildir.

## Hastane nasıl kullanabilir?

1. **PACS'ta görmek:** SEG (ve istenirse SR) PACS'a elle ya da hastanenin DICOM gönderme aracıyla yüklenir; özgün çalışmanın
   altında yeni seri olarak görünmesi beklenir. NeuraScan ağa kendisi göndermez.
2. **Başka bir programda açmak:** SEG okuyan bir görüntüleyicide özgün seriyle birlikte açılır.
3. **Araştırma veritabanı:** FHIR dosyası kimlik taşımadan ölçümleri aktarır.

Gerçek kullanımdan önce hastanenin bilgi işlem ve radyoloji birimleri bir test sunucusunda denemelidir.

## Ne denendi?

| Deneme | Sonuç |
|---|---|
| FHIR: resmî R4 JSON şeması (kimliği `http://hl7.org/fhir/json-schema/4.0`, npm'deki kopyası) | Altı tür vaka ve örnek vaka geçerli |
| FHIR: `fhir.resources` kütüphanesinin R4B (4.3.0) modelleri | Aynı altı vaka geçerli |
| SEG: eksen, sagital, koronal, eğik, aynalı kesitler; düz ve ters sıra; farklı saklanmış maske (24 birleşim) | Her voksel birebir aynı |
| SEG ve SR: iki gerçek açık seri (IDC `upenn_gbm`, bir hasta: aksiyel FLAIR 60 kesit, sagital T2 192 kesit), **yapay** maske | Her voksel birebir aynı |
| SEG ve SR: `dciodvfy` (dicom3tools 1.00, 2024-01-18) | 0 hata. İki gerçek seride kaynaktan gelen iki uyarı: boş "Study ID" ve tek parçalı hasta adı |
| Sunucu üzerinden uçtan uca: gerçek çalışma (UPENN-GBM-00494), gerçek v2 modelinin çizimi, SEG ve SR | İkisi de üretildi; `dciodvfy` 0 hata, yukarıdaki türden üç uyarı ("Study ID", "Study Time", ad biçimi) |

Gerçek seriler bir hatayı da gösterdi: bu dosyalarda "kesitler arası mesafe" alanı yanlıştı (3 mm yerine 1 mm). NeuraScan
bu alanı kopyalamaz, mesafeyi kesitlerin konumundan hesaplar.

## Ne denenmedi?

- Gerçek bir PACS, HBYS/RIS ya da FHIR sunucusu; e-Nabız ya da Sağlık Bakanlığı biçimleri.
- OHIF, 3D Slicer, Weasis gibi görüntüleyicilerde görünüm.
- FHIR'ın bütün kuralları: şema yapıyı denetler, terim kümelerini ve iş kurallarını değil. HL7'nin kendi doğrulayıcısı çalıştırılmadı.
- Gerçek model çizimiyle birden fazla hasta (yalnızca bir çalışma denendi) ve başka üreticilerin cihazlarından seriler.
- Klinik doğruluk: bu dosyalar ölçümü taşır, doğru olduğunu göstermez.

## Geliştirici için

```python
from backend.interop import fhir, dicom_seg, dicom_sr

paket = fhir.bundle(case)                                   # dict; patient_code= ve study_uid= isteğe bağlı
dicom_seg.write(kaynak_klasor, maske_nifti, case, "seg.dcm")  # maske: geçerli çizimin to_native çıktısı
dicom_sr.write(kaynak_klasor, "seg.dcm", case, "sr.dcm")
```

Kullanıcıya gösterilecek hatalar `backend.interop.common.InteropError` ile gelir. İsteğe bağlı testler:
`NEURASCAN_R4_SCHEMA` (resmî `fhir.schema.json`; `jsonschema` paketi de gerekir) ve `NEURASCAN_TEST_DICOM` (her alt klasöründe
bir gerçek seri olan klasör).
