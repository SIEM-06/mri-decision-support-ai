# 3 dakikalık jüri sunumu

Programla gelen örnek hastayla yapılır. Model dosyası, internet ve ekran kartı gerekmez.

> Sunumda söylenmeyecekler: "tanı koyar", "doktordan iyi", "klinikte kullanılıyor", "%... doğruluk". Doğrusu: "Araştırma prototipi. Çizer ve ölçer, kararı radyolog verir."

## Sunumdan önce

1. **Bir gün önce** programı sunum bilgisayarında bir kez aç: Windows'ta `NeuraScan-Baslat.bat`, Linux/macOS'ta `./baslat.sh`. İlk açılış paketleri indirir; internet ister ve birkaç dakika sürer.
2. **Örnek hastayı aç** düğmesini bir kez dene, 3B görünümün o bilgisayarda çalıştığını gör.
3. Sunumdan hemen önce programı yeniden başlat ve açılış ekranında bırak. Siyah pencereyi kapatma.
4. Yedek olarak ekran görüntülerini hazır tut: [`baslangic.png`](img/baslangic.png), [`vaka.png`](img/vaka.png), [`3b.png`](img/3b.png). Önceden oluşturulmuş bir PDF rapor da işe yarar.

Üstte "Model yok" yazabilir. Örnek hasta için sorun değildir; onun analizi hazır gelir.

## Akış

| Süre | Ekranda | Söylenecek |
|---|---|---|
| **0:00-0:25** | Açılış ekranı | "Beyin tümörü takibinde radyolog aynı tümörü her çekimde yeniden ölçer. Elle hacim ölçmek uzun sürer; tek kesitten çap ölçümü de okuyandan okuyana değişebilir. NeuraScan bu ölçümün taslağını çıkarır. Tanı koymaz." |
| **0:25-0:45** | **Örnek hastayı aç** | "Bu, açık bir veri setinden gerçek bir hastanın çekimi. Görüntüler bu bilgisayardan çıkmıyor." |
| **0:45-1:15** | **G** ile en büyük kesit, **FLAIR** ve **T1ce** arasında geçiş, **O** ile maskeyi kapatıp aç | "Model üç bölge çiziyor: tüm tümör, tümör çekirdeği, kontrast tutan kısım. Maskeyi kapatıp alttaki görüntüye bakabiliyorum. Radyoloğun ilk yapacağı şey bu kontroldür." |
| **1:15-1:40** | Ölçüm tablosu ve özet cümle | "Tüm tümör 29,3 cm³, en büyük çap 57 × 37 mm. Bu cümleyi bir dil modeli yazmıyor; sayılar maskeden hesaplanıp sabit bir kalıba yerleşiyor." |
| **1:40-2:05** | Örnek kutusundaki bağlantıyla yapay takip çekimini aç, **Takip** bölümü | "Bu ikinci çekim gerçek değil: açık veride takip çekimi olmadığı için ilkinden bilgisayarla ürettik, ekranda da yazıyor. Fark 29,3'ten 21,8 cm³'e; bir tedavi sonucu göstermiyor. Gösterdiği şey karşılaştırmanın nasıl çalıştığı. Program 'yanıt var' ya da 'ilerleme var' demez, yalnızca farkı yazar." |
| **2:05-2:30** | **E** ile düzeltme, fırçayla küçük bir değişiklik, **Vazgeç** | "Çizim yanlışsa radyolog düzeltir. Kaydedince ölçümler yenilenir, modelin ilk çizimi de saklanır." |
| **2:30-3:00** | **Model** bölümü | "Modeli kendimiz eğittik ve hiç görmediği 55 hastada ölçtük. Tüm tümörde Dice 0,91, çekirdekte 0,83, kontrast tutan kısımda 0,72. En zayıf yerimiz sonuncusu: 55 hastanın 9'unda 0,5'in altında. Başka hastane verisinde henüz denemedik. Sıradaki işimiz bu." |

Zaman kalırsa **D** ile 3B görünümü ya da **PDF rapor oluştur** düğmesini göster. **Kararsızlığı hesapla** düğmesini sahnede kullanma: model dosyası ister ve bir analizin yaklaşık dört katı sürer.

### Bir şey ters giderse

- **Sayfa açılmadı:** adres `http://127.0.0.1:8000`. Port doluysa `python -m backend --port 8001`.
- **3B görünmüyor:** Üçlü görünümle devam et, `3b.png` dosyasını göster.
- **Program kapandı:** başlatıcıya yeniden tıkla. Olmazsa yedek görüntülerle anlat, vakit kaybetme.

## Olası sorular ve dürüst cevaplar

**Ne kadar doğru?**
BraTS2020'nin ayrılmış 55 test hastasında ortalama Dice: WT 0,910 (%95 güven aralığı 0,895-0,924), TC 0,825 (0,766-0,878), ET 0,719 (0,641-0,790). Dice iki çizimin örtüşmesidir; "yüzde 91 doğru teşhis" demek değildir. Test hastaları eğitimle aynı veri setindendir. Başka hastanede sonucun ne olacağını bilmiyoruz. Ayrıntı: [`MODEL_KARTI.md`](MODEL_KARTI.md).

**Kontrast tutan bölge (ET) neden daha zayıf?**
ET 55 hastanın 9'unda 0,5'in altında, bunların 5'inde sıfır. Medyan 0,848, yani çoğu hastada iyi, birkaçında hiç tutmuyor. Beşin ikisinde model bölgeyi yanlış yere çizmiş. Üçünde bölge yalnızca modelde ya da yalnızca uzman maskesinde var; böyle bir durumda Dice sıfırdır. ET çoğu zaman küçük olduğu için birkaç voksellik hata da puanı çok düşürür. Tek tek nedenlerini henüz incelemedik.

**Bu örnek hasta eğitim verisinde var mıydı?**
Olabilir. Örnek, eski BraTS yarışmalarından derlenen Medical Segmentation Decathlon'dan geliyor, model ise BraTS2020 ile eğitildi. Bu yüzden örnekteki çizimi başarı kanıtı olarak göstermiyoruz. Kanıt, 55 test hastasıdır.

**Hacim ölçümünüz kaç cm³ yanılıyor?**
Bilmiyoruz. Ölçen kodu ve defteri yazdık ([`kaggle_degerlendirme.ipynb`](../notebooks/kaggle_degerlendirme.ipynb)), henüz çalıştırmadık. Dice'tan hacim hatası çıkarılamaz.

**Program ne zaman yanıldığını biliyor mu?**
Hayır, güven yüzdesi vermiyoruz. Aynalanmış görüntülerde çizimin değiştiği yerleri gösterebiliyoruz. Bu, modelin kararsız olduğu yeri gösterir; kararlı ama yanlış olduğu yeri göstermez.

**Raidionics ve FeTS zaten var. Farkınız ne?**
İkisi de açık kaynak ve bazı konularda bizden ileride. [Raidionics](https://pmc.ncbi.nlm.nih.gov/articles/PMC10511510/) birden çok tümör türünü destekliyor, DICOM okuyor, ön işlemeyi kendisi yapıyor ve standart rapor üretiyor. [FeTS](https://pmc.ncbi.nlm.nih.gov/articles/PMC9592188) birkaç modeli birleştiriyor, ön işleme ve elle düzeltme sunuyor, hastaneler arasında veri paylaşmadan eğitime olanak veriyor. Bizim odağımız daha dar: Türkçe arayüz ve rapor, düzeltilmiş maskeden yeniden ölçüm, tarihli takip ve her ölçümün hangi dosya ve modelden geldiğinin kaydı. Yeni bir algoritma iddiamız yok. İki aracı yan yana denemedik; bildiklerimiz makalelerinden.

**NeuroQuant ve icobrain gibi ticari ürünler?**
Onlar şirket ürünü, biz öğrenci prototipiyiz. Cortechs.ai, [NeuroQuant'ın beyin tümörü ölçümü ve takibi yaptığını duyurdu](https://www.appliedradiology.com/news/cortechs-ai-expands-neuroquant-to-revolutionize-brain-tumor-imaging-with-ai). GE HealthCare da icobrain'in tümör sürümü için FDA'ya başvurduğunu, sonucun beklendiğini [açıkladı](https://www.gehealthcare.com/en/about/newsroom/press-releases/ge-healthcare-s-icometrix-aims-to-advance-multiple-sclerosis-assessment-and-tumor-segmentation-with-u-s-fda-510-k-submission-of-expanded-icobrain-capabilities) (29.11.2026). Onlarla doğruluk karşılaştırması yapmadık, daha iyi olduğumuzu söylemiyoruz. Farkımız kodun ve test sonuçlarının açık olması.

**Hastanede kullanılabilir mi?**
Bugün hayır. Tıbbi cihaz değil, CE, FDA ya da TİTCK onayı yok. Klinik amaçla sunulsaydı AB kurallarında (MDR Kural 11) büyük olasılıkla en az Sınıf IIa tıbbi cihaz sayılırdı. Bunun için klinik doğrulama, kalite sistemi ve etik kurul onaylı çalışma gerekir.

**Hastaneden gelen bir çekimi yükleyebilir miyim?**
Doğrudan hayır. DICOM okumuyor; hizalama ve kafatası çıkarma da yapmıyor. BraTS gibi hazırlanmış dört NIfTI dosyası istiyor. Uymayan dosyada uyarır; sekansların boyutları tutmuyorsa analiz yapmaz.

**Hasta verisi nereye gidiyor?**
Hiçbir yere. Program yalnızca kendi bilgisayarına hizmet verir, internete istek göndermez. Gerçek hasta verisi hiç kullanmadık.

**Bu projede yapay zekâdan yardım aldınız mı?**
Evet. Kodun, testlerin, belgelerin ve arayüzün büyük bölümü Claude (Anthropic) ile yazıldı; git geçmişinde açıkça görünüyor. Programın içinde dil modeli yok. Tümörü çizen model ayrı bir ağdır, onu BraTS2020 verisiyle Kaggle'da eğittik. Bu sorunun devamı "peki siz ne yaptınız?" olur. **Her üye kendi yaptığını kendi cümlesiyle hazırlasın** ve anlattığı bölümü [`KOD_REHBERI.md`](KOD_REHBERI.md) içinden çalışsın.

**Sırada ne var?**
Başka bir veri setinde doğrulama, hacim hatasının ölçülmesi, hizalama ve DICOM desteği. Sonra radyologlarla kullanılabilirlik çalışması.
