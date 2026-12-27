# UCSF skorundaki kaybın ayrıştırılması: etiket tanımı mı, domain shift mi?

Yazılış: 27 Aralık 2026, hizalanmış hiçbir sayı hesaplanmadan önce. Arda'nın istediği kontroller.
**Kör değiliz:** bölge ve derece bazlı Dice'lar (v3: WT 0,899, TC 0,502, ET 0,670) daha önce görüldü. Bu yüzden buradaki her şey post-hoc tanıdır; önceden sabitlenen ana sonuç **0,690 olarak kalır**.

## Etiketler
| Değer | BraTS 2020 (eğitim) | UCSF-PDGM / BraTS 2021 |
|---|---|---|
| 1 | nekroz **ve kontrast tutmayan tümör** (NCR/NET) | yalnızca nekroz (NCR) |
| 2 | ödem | ödem **ve kontrast tutmayan, infiltre tümör** |
| 4 | kontrast tutan (ET) | kontrast tutan (ET) |

Kontrast tutmayan tümör bir şemada 1'in, ötekinde 2'nin içindedir ve ayrı yazılmamıştır. Modelin 1 çıktısı sonradan bölünemez; şemalar birbirine **çevrilemez**.

## Hizalama kuralı
İki şemada da aynı anlama gelen bölgeler:
- **WT** = 1 ∪ 2 ∪ 4
- **ET** = 4
- **WT∖ET** = 1 ∪ 2 (kontrast tutmayan her şey)

TC (1 ∪ 4) ortak değildir, hizalanmış skora girmez.
**Ortak skor** = hasta başına WT ve ET Dice'ının ortalaması; hastalar üzerinden ortalama, bootstrap %95 aralık. WT∖ET ayrıca yazılır, ortalamaya girmez (WT ile ET'den türediği için iki kez sayılmasın).

Bu skor 0,690 ile **karşılaştırılamaz**: en düşük bölge çıkarıldığı için kendiliğinden yükselir. Karşılaştırması, aynı skorun kendi 55 test hastamızdaki değeridir. Aradaki fark, etiket tanımından arındırılmış dış kayıptır. O da bütünüyle domain shift değildir: derece dağılımı da farklıdır. Bu yüzden derece 4 ayrıca kendi testimizin HGG hastalarıyla kıyaslanır.

## Tablolar
1. Derece 2-3 ve derece 4: WT, TC, ET, WT∖ET Dice.
2. TC: hasta başına precision ve recall (tahmin boşsa precision, gerçek boşsa recall tanımsızdır; sayıları yazılır) ve havuzlanmış değerler. Yanlış pozitif TC voksellerinin yüzde kaçı UCSF etiket 2'ye, yüzde kaçı etiket 0'a düşüyor. Hem havuzlanmış hem hasta medyanı.
3. ET: gerçek ET'si boş hasta sayısı, kaçında yanlış pozitif yüzünden Dice 0, yanlış pozitif hacminin dağılımı; ET'si dolu hastalarda ayrı Dice.

## ET hacim eşiği
Aday eşikler ve kabul kuralı `src/brats/tune.py`'dedir, UCSF'ye bakılarak değiştirilmez. Kendi doğrulama setimizdeki (55 hasta) en iyi aday 100 voksel idi (ET 0,803 → 0,817), ama gerçek ET'si olan bir hastayı sildiği için kural reddetti ve eşik 0 kaldı. UCSF'de **yalnızca bu 100 voksellik aday** tanı olarak denenir: kaç uydurma ET siliniyor, kaç gerçek ET kayboluyor. Başka eşik denenmez.

## Sonuç (27 Aralık 2026)
Yeniden çalıştırılan 202 hastanın Dice'ları yayımlanan dosyayla birebir aynı çıktı. Ana sonuç **0,690** değişmedi; aşağısı post-hoc tanıdır. Sayılar: `results/segresnet_v3/external_ucsf_pdgm/label_gap.json`, kod: `src/brats/label_gap.py`.

**1. Dereceye göre Dice**

| | Hasta | WT | TC | ET | WT∖ET | Ortak skor (%95 aralık) |
|---|---|---|---|---|---|---|
| UCSF derece 2-3 | 99 | 0,876 | 0,087 | 0,468 | 0,871 | 0,672 (0,623-0,721) |
| Kendi testimiz, LGG | 10 | 0,909 | 0,774 | 0,418 | - | 0,664 (0,538-0,797) |
| UCSF derece 4 | 103 | 0,921 | 0,901 | 0,864 | 0,871 | 0,892 (0,876-0,907) |
| Kendi testimiz, HGG | 45 | 0,923 | 0,896 | 0,819 | - | 0,871 (0,842-0,896) |
| UCSF hepsi | 202 | 0,899 | 0,502 | 0,670 | 0,871 | 0,784 (0,754-0,813) |
| Kendi testimiz, hepsi | 55 | 0,921 | 0,873 | 0,746 | - | 0,834 (0,793-0,870) |

Aynı derecede kıyaslayınca ortak skorda dış hastane kaybı **görünmüyor**. Toplamdaki 0,834 → 0,784 farkı derece dağılımından gelir (bizde %18 LGG, UCSF'te %49 derece 2-3). LGG tarafında yalnızca 10 hastamız var; oradaki aralık geniş, küçük bir kayıp gizli kalabilir. LGG/HGG ile WHO 2021 dereceleri de birebir aynı şey değildir.

**2. TC, derece 2-3**
- 99 hastanın 71'inde uzman TC'si boş; model bunların 69'unda TC çizmiş (ortanca 24,9 cm³).
- Havuzlanmış precision 0,06, recall 0,89. Hasta ortancası: precision 0,00 (95 hasta), recall 0,92 (28 hasta).
- Yanlış pozitif TC voksellerinin **%97,1'i UCSF etiket 2'nin içinde, %2,9'u arka planda** (hasta ortancası %98,7).
- Derece 4'te precision 0,92, recall 0,94; yanlış pozitif zaten az, %78'i etiket 2'de.

Bu, etiket tanımı açıklamasıyla tutarlıdır; tek başına kanıt değildir, çünkü etiket 2 gerçek ödemi de içerir. Destekleyen ikinci bulgu: aynı model, kendi etiket tanımıyla ölçülen 10 LGG hastasında TC'de 0,774 alıyor.

**3. ET**
- Gerçek ET'si boş 75 hastanın hepsi derece 2-3. **39'unda (%52) yanlış pozitif yüzünden Dice 0.** 39'un 26'sında uydurma 100 vokselden (0,1 cm³) az; 7'sinde 0,5 cm³ ile 1,2 cm³ arasında, 2'sinde 3,7 ve 6,8 cm³.
- ET'si dolu hastalarda Dice: hepsi 0,782 (127 hasta), derece 4'te 0,864 (103), **derece 2-3'te 0,430 (24 hasta; 7'sinde tamamen kaçmış)**. Bu etiket farkı değil, gerçek model hatasıdır. Kendi LGG hastalarımızda da ET zayıftır.

**4. 100 voksellik ET eşiği (yalnızca tanı)**
Boş ET'de Dice 0 olan hasta 39'dan 13'e iner, ET Dice 0,670'ten 0,795'e çıkar; ama gerçek ET'ye değen 3 çizim silinir (2'si derece 4). İkisi zaten neredeyse kaçmıştı (Dice 0,01); biri işe yarar bir çizimdi (0537: gerçek 140 voksel, Dice 0,62). Artışın çoğu 0/1 puanlama kuralından gelir, ET çizimi iyileşmez. Eşik **açılmadı**: kendi doğrulama setimizin kuralı reddetmişti ve UCSF'ye bakarak açmak bu hastaları ayar verisine çevirirdi. Doğrulama setimizde ET'si boş yalnızca 4 hasta var; sağlam bir eşik için yetmez.

## Okuması
| Kaybın kaynağı | Durum |
|---|---|
| Etiket tanımı | TC'nin derece 2-3'teki çöküşünün başlıca açıklaması |
| Derece dağılımı | ortak skordaki farkın görünen kısmının tamamı |
| Hastane / cihaz farkı | aynı derecede gösterilemedi |
| Gerçek model hatası | derece 2-3'te ET: uydurma (39/75) ve kaçırma (7/24) |
