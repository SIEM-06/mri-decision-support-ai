# 3 dakikalık jüri sunumu (v4.2)

Aynı hastanın iki **gerçek** çekimiyle yapılır; yedek plan programla gelen örnek hastadır. Aşağıdaki her adım 1366 × 768 ekran boyunda, gerçek model ve gerçek sunucuyla denendi.

> Sunumda söylenmeyecekler: "tanı koyar", "doktordan iyi", "klinikte kullanılıyor", "%... doğruluk", "hasta kötüleşmiş", "tedavi işe yaramamış". Doğrusu: "Araştırma prototipi. Çizer, ölçer, farkı gösterir. Kararı radyolog verir."

## Sunumdan önce

**Bir gün önce** (yaklaşık yarım saat ayır):

1. Programı sunum bilgisayarında aç: Windows'ta `NeuraScan-Baslat.bat`, Linux/macOS'ta `./baslat.sh`. İlk açılış paketleri indirir; internet ister.
2. `models/` klasöründe `best_model.pt` olsun. Sağ üstte **Test Dice WT 0,91 · TC 0,78 · ET 0,83** yazmalı.
3. `demo_pair` klasöründeki iki çekimi aç. Klasör depoda **yoktur** (hasta görüntüsü git'e konmaz), ayrıca kopyalanır. Açılış ekranında **Hazırlanmış dört dosyam var** → **Dört dosyayı birlikte seç**:

   | Klasör | Hasta etiketi | Çalışma tarihi | Vaka adı |
   |---|---|---|---|
   | `1_onceki` | `DEMO-353` | 02.10.2008 | Gerçek hasta, önceki |
   | `2_sonraki` | `DEMO-353` | 30.01.2009 | Gerçek hasta, sonraki |

   Etiket ikisinde de aynı olmalı. Tarayıcın İngilizceyse tarih kutusu ay/gün/yıl sırasıdır. Dört çekirdekli, ekran kartsız makinede her analiz yaklaşık 40 saniye sürdü.
4. Sonraki çekim açıkken **H**'ye bas ve haritayı bekle (yarım dakika kadar). Harita saklanır: programı yeniden başlattıktan sonra bir saniyede açıldı.
5. **D** ile 3B görünümü o bilgisayarda dene. Aşağıdaki akışı süre tutarak iki kez yap.
6. Yedek: **PDF rapor oluştur** ile raporu kaydet, [`degisim.png`](img/degisim.png) ve [`3b.png`](img/3b.png) dosyalarını hazır tut. Bu iki resim örnek hastadandır, `DEMO-353` değildir.

**Sunumdan hemen önce:** programı ve açılış ekranını aç, siyah pencereyi kapatma. Bir slaytta kaynağı göster (lisans bunu ister): *"Görüntüler: Bakas ve ark., UPENN-GBM, TCIA, doi.org/10.7937/TCIA.709X-DN49, CC BY 4.0; NeuraScan ile işlendi."*

## Akış

| Süre | Ekranda | Söylenecek |
|---|---|---|
| **0:00-0:20** | Açılış ekranı | "Beyin tümörü takibinde radyolog aynı tümörü her çekimde yeniden ölçer. Asıl soru şudur: geçen seferden beri nerede ne değişti? NeuraScan bunun taslağını çıkarır. Tanı koymaz." |
| **0:20-0:40** | Üstteki listeden **DEMO-353 · 30.01.2009** | "Bu, Pennsylvania Üniversitesi'nin herkese açık, kimliksizleştirilmiş verisinden gerçek bir hasta. Analizi önceden yaptık, bu bilgisayarda bir dakikaya yakın sürüyor. Görüntüler buradan çıkmıyor." |
| **0:40-1:05** | **3** (T1ce), **O** üç kez (çizgi → dolgu → kapalı → çizgi), **G** | "Model üç bölge çiziyor: tüm tümör, çekirdek, kontrast tutan kısım. Maskeyi kapatıp alttaki görüntüye bakabiliyorum. Radyoloğun ilk yapacağı şey bu kontroldür. Tüm tümör 162 cm³. Cümleyi dil modeli yazmıyor, sayılar maskeden geliyor." |
| **1:05-1:45** | **H** (harita), **B** iki kez (önceki / sonraki), **Kontrast tutan** | "Dört ay önceki çekimi bugünkünün üzerine oturttu. Solda önceki, sağda sonraki. Sarı: yalnızca yeni çekimde işaretli. Mavi çizgili: yalnızca eskisinde. Kontrast tutan kısım 16'dan 46 cm³'e çıkmış; bu kesitte yanda ikinci bir parlak alan var." |
| **1:45-2:05** | Üstteki cümle: **Kenar belirsizliği 26,9 cm³** | "Her farkın yanında belirsizliği de yazıyor. Fark bunun altındaysa ekran sarıya döner ve bunu en başta söyler. Programın bilmediği şey nedeni: veri setindeki bu takip hastaları arada ameliyat ve tedavi görüyor. 'İlerleme var' demiyoruz, farkı gösteriyoruz." |
| **2:05-2:15** | **D** (3B), fareyle bir kez döndür, **A**, **H** | "Aynı harita üç boyutta. Yalnızca genel bakış için; ölçüm kesitlerde yapılır." |
| **2:15-2:35** | **E**, fırçayla küçük bir çizgi, **Vazgeç** → **Kaydetmeden çık** | "Çizim yanlışsa radyolog düzeltir. Kaydetseydim ölçümler yenilenir, eski harita geçersiz olurdu. Modelin ilk çizimi de saklanır." |
| **2:35-3:00** | Sağ üstte **Test Dice** düğmesi | "Modeli kendimiz eğittik, görmediği 145 hastada ölçtük. Her nokta bir hasta. Tüm tümörde Dice 0,91, çekirdekte 0,78, kontrast tutan kısımda 0,83. En zayıf yerimiz çekirdek: 145 hastanın 22'sinde 0,5'in altında. Başka bir hastanenin 202 hastasında da sınadık; orada ortalama 0,84." |

Zaman kalırsa **PDF rapor oluştur**. **Kararsızlığı hesapla** düğmesini ve yeni bir analizi sahnede başlatma: ikisi de bekletir. Düzeltmeyi sahnede **kaydetme**: program her elle düzeltmeye "radyolog düzeltmesi" der, haritayı da yeniden çıkarmak gerekir.

### Neden bu hasta?

Programla gelen örneğin takip çekimi yapaydır; farkı da belirsizliğin ancak sınırındadır (9,9'a karşı 9,9 cm³). Değişim haritasını anlatmaya yetmez. `DEMO-353`'te ise fark üç bölgede de sınırın üstünde: tüm tümörde büyüyen 69,0 (sınır 33,6), çekirdekte 46,8 (15,1), kontrast tutanda 36,7 cm³ (26,9). Bunun dürüst karşılığı da şudur ve sorulursa söylenir:

- **Hastayı biz seçtik**, çünkü harita onda açık görünüyor. Tipik sonuç değildir.
- **Arada tedavi var.** Veri setinin makalesine göre takip çekimleri, ikinci kez ameliyat edilen hastalardan geliyor. Bu hastanın tedavi kaydına bakmadık.
- **Model bu hastayı eğitimde görmüş olabilir.** Aynı koleksiyondan 173 vaka BraTS'ta kullanıldı; hangileri olduğunu bilmiyoruz. Çizimi başarı kanıtı olarak gösterme.
- **Tarihler kaydırılmıştır**; doğru olan aradaki 120 gündür.
- "Büyüyen" kısım bir maske farkıdır. Ameliyat, ışın etkisi, doku kayması ya da model hatası da olabilir.

### Yedek plan: örnek hasta (model ve internet gerekmez)

`demo_pair` ya da model yoksa **Örnek hastayı aç**. Gerçek çekim gelir (29,3 cm³, 57 × 37 mm). Panelde **Diğer çekimi aç** bağlantısı yapay takip çekimini açar. Şunu mutlaka söyle: "Bu ikinci çekim gerçek değil, bilgisayarla ürettik; ekranda da YAPAY yazıyor. Yalnızca aracın çalışmasını gösteriyor." **H** haritayı çıkarır (yarım dakika kadar); ekran farkın sınırda olduğunu sarı kutuda söyler. Bu, programın emin olmadığını nasıl yazdığını anlatmak için iyi bir örnektir.

### Bir şey ters giderse

- **Sayfa açılmadı:** adres `http://127.0.0.1:8000`. Port doluysa `python -m backend --port 8001`.
- **Harita yok, "Karşılaştırmak için..." yazıyor:** iki vakanın hasta etiketi aynı mı, ikisinin tarihi girildi mi? *Çalışma bilgisi* bölümünden düzelt.
- **Tuş çalışmıyor:** imleç metin kutusunda kalmıştır; görüntüye bir kez tıkla.
- **3B görünmüyor:** kesitlerle devam et.
- **Program kapandı:** başlatıcıya yeniden tıkla; vakalar durur. Olmazsa PDF raporla anlat.

## Olası sorular ve dürüst cevaplar

**Ne kadar doğru?**
Eğitimde görmediği 145 test hastasında ortalama Dice: WT 0,910 (%95 güven aralığı 0,891-0,926), TC 0,785 (0,731-0,836), ET 0,835 (0,797-0,870). Dice iki çizimin örtüşmesidir; "yüzde 91 doğru teşhis" demek değildir. Test hastaları eğitimle aynı kaynaklardandır. Başka bir hastanenin (UCSF) 202 hastasında WT 0,912, TC 0,788, ET 0,815. Derece 4 tümörlerde 0,923 / 0,917 / 0,862; derece 2-3'te 0,901 / 0,654 / 0,767. Bu testlere iki kez baktık, yani sonuç bağımsız bir doğrulama değildir. Türkiye'deki bir hastanede sonucun ne olacağını bilmiyoruz. Ayrıntı: [`MODEL_KARTI.md`](MODEL_KARTI.md).

**En zayıf yeriniz neresi?**
İki yer var. Çekirdek (TC) 145 hastanın 22'sinde 0,5'in altında, 16'sında sıfır. Bunun bir kısmı ölçümden gelir: eski 55 hastanın düşük dereceli olanlarında uzman, kontrast tutmayan tümörü çekirdek saymış; modelimiz yeni tanımla öğrendi ve saymıyor. İkincisi gerçek hata: UCSF'nin derece 2-3 hastalarında kontrast tutan bölge (ET) varsa Dice 0,538, ve 24 hastanın 4'ünde bölge tamamen kaçırıldı. ET bu tümörlerde çoğu zaman çok küçüktür.

**Bu hastada tümör ilerlemiş mi?**
Bunu biz söyleyemeyiz. Modelin işaretlediği hacim artmış. Arada tedavi var; ameliyat ve ışın sonrası değişiklikler de kontrast tutabilir. Ayrımı radyolog, hastanın öyküsüyle birlikte yapar.

**Kenar belirsizliği nedir?**
Tümör sınırı her yerde 1 mm oynasa hacim ne kadar değişir, onu yazıyoruz. Bunun altındaki fark, hiç değişmemiş bir tümörde de çıkabilir. Güven aralığı değildir. Model aynı başı ikinci kez çizdiğinde 17 denemenin 2'sinde tüm tümör farkı bu sınırı aştı. Bu yüzden sınırın üstündeki farkta da "kontrol et" yazıyor. Ayrıntı: [`DEGISIM_HARITASI.md`](DEGISIM_HARITASI.md).

**İki çekim yanlış üst üste gelirse?**
Uyum 0,38'in altındaysa harita çıkarılmaz, nedeni yazılır. Denediğimiz 118 yanlış hasta çiftinin hepsi reddedildi. Yine de kabul edilen bir harita birkaç milimetre kaymış olabilir.

**Bu hasta eğitim verisinde var mıydı?**
Olabilir, ikisi için de bilmiyoruz. `DEMO-353` UPENN-GBM'den geliyor ve o koleksiyondan 173 vaka BraTS'ta kullanıldı. Programla gelen örnek, eski BraTS yarışmalarından derlenen Medical Segmentation Decathlon'dan. Bu yüzden ikisindeki çizimi de başarı kanıtı olarak göstermiyoruz. Kanıt, 145 test hastasıdır.

**Hacim ölçümünüz kaç cm³ yanılıyor?**
145 test hastasında mutlak hatanın medyanı tüm tümörde 4,2, çekirdekte 0,8, kontrast tutan kısımda 0,6 cm³. Bu ortadaki hastadır; bazı hastalarda hata çok daha büyüktür (tüm tümörde en çok 60, çekirdekte 105, kontrast tutan kısımda 64 cm³).

**Program ne zaman yanıldığını biliyor mu?**
Hayır, güven yüzdesi vermiyoruz. Aynalanmış görüntülerde çizimin değiştiği yerleri gösterebiliyoruz. Bu, modelin kararsız olduğu yeri gösterir; kararlı ama yanlış olduğu yeri göstermez.

**Raidionics ve FeTS zaten var. Farkınız ne?**
İkisi de açık kaynak ve bazı konularda bizden ileride. [Raidionics](https://pmc.ncbi.nlm.nih.gov/articles/PMC10511510/) birden çok tümör türünü destekliyor, DICOM okuyor, ön işlemeyi kendisi yapıyor ve standart rapor üretiyor. [FeTS](https://pmc.ncbi.nlm.nih.gov/articles/PMC9592188) birkaç modeli birleştiriyor, ön işleme ve elle düzeltme sunuyor, hastaneler arasında veri paylaşmadan eğitime olanak veriyor. Bizim odağımız daha dar: iki tarih arasındaki değişimi belirsizliğiyle birlikte haritada göstermek, güvenemediği hizalamada susmak, Türkçe arayüz ve rapor, düzeltilmiş maskeden yeniden ölçüm ve her ölçümün hangi dosya ve modelden geldiğinin kaydı. Yeni bir algoritma iddiamız yok. İki aracı yan yana denemedik; bildiklerimiz makalelerinden.

**NeuroQuant ve icobrain gibi ticari ürünler?**
Onlar şirket ürünü, biz öğrenci prototipiyiz. Cortechs.ai, [NeuroQuant'ın beyin tümörü ölçümü ve takibi yaptığını duyurdu](https://www.appliedradiology.com/news/cortechs-ai-expands-neuroquant-to-revolutionize-brain-tumor-imaging-with-ai). GE HealthCare da icobrain'in tümör sürümü için FDA'ya başvurduğunu, sonucun beklendiğini [açıkladı](https://www.gehealthcare.com/en/about/newsroom/press-releases/ge-healthcare-s-icometrix-aims-to-advance-multiple-sclerosis-assessment-and-tumor-segmentation-with-u-s-fda-510-k-submission-of-expanded-icobrain-capabilities) (29.11.2026). Onlarla doğruluk karşılaştırması yapmadık, daha iyi olduğumuzu söylemiyoruz. Farkımız kodun ve test sonuçlarının açık olması.

**Hastanede kullanılabilir mi?**
Bugün hayır. Tıbbi cihaz değil, CE, FDA ya da TİTCK onayı yok. Klinik amaçla sunulsaydı AB kurallarında (MDR Kural 11) büyük olasılıkla en az Sınıf IIa tıbbi cihaz sayılırdı. Bunun için klinik doğrulama, kalite sistemi ve etik kurul onaylı çalışma gerekir.

**Hastaneden gelen bir çekimi yükleyebilir miyim?**
Evet: DICOM klasörünü ya da ZIP'i bırakırsın. Program hangi serinin hangi sekans olduğunu tahmin eder, sen onaylarsın; sonra beyni ayırır, sekansları hizalar ve çizer. Bu sunumdaki hastanın DICOM klasörünü de böyle açtık, dört çekirdekli bilgisayarda çekim başına yaklaşık üç dakika sürdü. Şimdiye kadar açık verilerle denedik; bir hastaneden doğrudan aldığımız çekimle denemedik. Bir sekans eksikse de çalışır, ama sonuç zayıflar; T1ce yoksa kontrast tutan bölgeye güvenilmez.

**Hasta verisi nereye gidiyor?**
Hiçbir yere. Program yalnızca kendi bilgisayarına hizmet verir, internete istek göndermez. Kullandığımız bütün çekimler kimliksizleştirilmiş, herkese açık araştırma verisidir. DICOM olarak dışa aktarılan dosya hastanın kimliğini taşır; ekran kaydetmeden önce bunu söyler.

**Bu projede yapay zekâdan yardım aldınız mı?**
Evet. Kodun, testlerin, belgelerin ve arayüzün büyük bölümü Claude (Anthropic) ile yazıldı; git geçmişinde açıkça görünüyor. Programın içinde dil modeli yok. Tümörü çizen model ayrı bir ağdır, onu BraTS2020 verisiyle Kaggle'da eğittik. Bu sorunun devamı "peki siz ne yaptınız?" olur. **Her üye kendi yaptığını kendi cümlesiyle hazırlasın** ve anlattığı bölümü [`KOD_REHBERI.md`](KOD_REHBERI.md) içinden çalışsın.

**Sırada ne var?**
Radyologlarla kullanılabilirlik çalışması ve Türkiye'den bir hastanenin çekimleriyle deneme.
