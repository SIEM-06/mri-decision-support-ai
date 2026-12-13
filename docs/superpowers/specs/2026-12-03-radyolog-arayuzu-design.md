# Radyolog çalışma ekranı: tasarım

> **Sonradan eklenen not (2026-12-12):** Bu belge ilk tasarımı olduğu gibi saklar. Aşağıda "hedef dışı" sayılan iki tarih karşılaştırması daha sonra eklendi: takip karşılaştırması (yalnızca ölçümler; çekimler hizalanmaz, yanıt kategorisi çıkarılmaz), hasta etiketi ve çalışma tarihi, girdi uyarıları ve vaka silme. Güncel davranış için bkz. [`docs/ARAYUZ.md`](../../ARAYUZ.md).

## Amaç ve neden
Radyolog tümörü zaten görür; vaktini alan ölçmek ve rapora dökmektir. Ekran, 3D SegResNet çıktısını ölçüme ve düz cümleye çevirir, modelin sınırını her vakada gösterir, radyoloğun değerlendirmesini kaydeder.

## Hedefler
- 4 NIfTI (FLAIR, T1, T1ce, T2) yükle, yerelde analiz et, üç düzlemde göster.
- Üç bölgenin hacmi (cm³), en geniş aksiyel çaplar (mm), taraf, orta hat geçişi, en büyük kesite atlama.
- Bulgu özeti: ölçümlerden şablonla kurulan Türkçe cümle (LLM yok).
- Katman aç/kapa, maske opaklığı, sekans değiştirme.
- Radyolog değerlendirmesi (uygun / kısmen / hatalı + not) kaydı; PDF rapor.
- Model bilgisi: hangi checkpoint, test Dice (varsa), "yalnızca glioma" uyarısı; demo modelde belirgin uyarı.

## Hedef dışı
DICOM içe aktarma, lob adı, iki tarih karşılaştırması, maske düzeltme, çok kullanıcı / giriş.

## Olmaması gerekenler
- "Güven %" ya da "şiddet" gibi ölçülmemiş skorlar.
- Hasta verisinin makine dışına çıkması (CDN dahil: tüm varlıklar yerel).
- Model yokken ya da demo modeldeyken gerçek sonuç izlenimi.

## Kısıtlar
Yerelde tek komutla çalışır (`python -m backend`), Node gerektirmez. Girdi BraTS biçiminde ön işlenmiş olmalı.

## Yaklaşımlar
1. Streamlit'i yeniden yazmak: hızlı, ama kesit gezme takılır. Kullanıcı reddetti.
2. FastAPI + React + NiiVue: gerçek görüntüleyici, ama derleme adımı ve Node bağımlılığı.
3. **FastAPI + düz HTML/CSS/JS + NiiVue (seçilen):** aynı görüntüleyici, derleme yok, kodun tamamı okunabilir. Kullanıcı "daha sade, stabil" istedi.
4. 3D Slicer eklentisi: kendi arayüzümüz olmaz.

## Tasarım
- `src/brats/analysis.py`: etiket haritası + affine → ölçümler ve özet cümle.
- `backend/`: FastAPI. Vaka = `data/cases/<id>/` klasörü (4 sekans, `seg.nii.gz`, `case.json`). Analiz arka plan iş parçacığında; durum `queued → running → done | failed`.
- `frontend/`: `index.html`, `app.css`, `app.js`, `vendor/niivue.js` (yerel kopya). Solda görüntüleyici, sağda panel.
- Model: `NEURASCAN_MODEL` ortam değişkeni, yoksa `models/best_model.pt`, o da yoksa `models/demo_model.pt` (demo uyarısıyla).
- `python -m backend.make_demo`: sahte veriyle demo model ve örnek vaka üretir.

## Görsel yön
Okuma odası: koyu, düşük parlaklıklı, renk yalnızca veride (maske renkleri). Sayılar tek aralıklı yazı tipiyle. Süs yok, animasyon yalnızca durum geçişlerinde.

## Benim kararlarım (kullanıcı "sen tasarla" dedi)
Taraf ve orta hat, beyin maskesinin sol-sağ orta noktasına göre yaklaşık hesaplanır ve ekranda "yaklaşık" diye belirtilir. Çaplar, tüm tümörün en büyük aksiyel kesitinde ölçülür. Eski Streamlit arayüzü kaldırılır.
