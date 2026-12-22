# Açılış ekranı görseli: kaynak ve lisans

`ornek-kesit.webp`, deponun MIT lisansının kapsamında **değildir**. Lisansı: Creative Commons Attribution-ShareAlike 4.0
International (**CC BY-SA 4.0**), https://creativecommons.org/licenses/by-sa/4.0/

**Kaynak:** Medical Segmentation Decathlon, Task01 (Brain Tumour), vaka `BRATS_306`, https://medicaldecathlon.com
(tam atıf: `backend/assets/sample/README.md`).

**Yapılan değişiklikler:** FLAIR çekiminin 68. aksiyel kesiti alındı, kırpıldı, dört kat büyütüldü ve üzerine modelin
kendi maskesinin sınırları çizildi (turuncu ödem, kırmızı kontrast tutan, mavi nekrotik çekirdek).

Görsel aracın ne yaptığını gösterir; doğruluk kanıtı değildir. Yeniden üretmek için:
`python frontend/img/make_landing_image.py`
