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
