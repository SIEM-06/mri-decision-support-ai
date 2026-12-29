# v4.2: test sonucu (29 Aralık 2026), altı şartın altısı tuttu

v4.2 = v4'ün verisi ve BraTS 2021 etiket tanımı; ET'li evre 2-3 hastaları ve küçük ET'ler eğitimde daha sık gösterildi (`docs/superpowers/specs/2026-12-29-v4.2-tasarim.md`). 102 epoch. Kurallar eğitimden önce yazıldı.

> **Kanıtın gücü:** test ikinci kez kullanıldı ve nereye bakılacağını v4'ün ilk test sonucu söyledi. Bu sonuç bağımsız, yeni bir testte doğrulanmış **sayılmaz**. Bu testle başka deneme yapılmayacak.

| Şart | v3 | v4 | v4.2 | v4.2 − v3 (%95 aralık) | Sonuç |
|---|---|---|---|---|---|
| 1. UCSF evre 2-3, ET Dice (99 hasta) | 0,468 | 0,792 | 0,767 | +0,299 (+0,208 / +0,392) | tuttu |
| 2. Aynı grupta tamamen kaçırılan ET (24 hastada, en çok 7) | 7 | 10 | **4** | | tuttu |
| 3. UCSF evre 4, (WT+ET)/2 (103 hasta) | 0,892 | 0,893 | 0,893 | +0,000 (−0,005 / +0,004) | tuttu |
| 4. Kendi 55 hastamız, (WT+ET)/2 | 0,834 | 0,861 | 0,859 | +0,026 (−0,001 / +0,059) | tuttu |
| 5. UCSF evre 2-3, ET'si olan 24 hastada ET Dice (en az 0,410) | 0,430 | 0,393 | **0,538** | +0,108 (+0,031 / +0,196) | tuttu |
| 6. Aynı grubun ET'siz 75 hastasında uydurma ET (en çok 19) | 39 | 6 | 12 | | tuttu |

## Yanında bilinmesi gerekenler
- **Ters yönde bir sonuç:** UTSW testinin evre 2-3, ET'li 10 hastasında ET Dice 0,732'den 0,675'e **düştü** (fark −0,057; −0,123 / −0,001). Hiçbiri tamamen kaçırılmadı. Grup küçük ve şart değildi, ama UCSF'teki artışın her hastanede geçerli olduğunu söyleyemeyiz.
- UTSW'nin tamamında (90 hasta) ET 0,752'den 0,856'ya çıktı (+0,104; +0,046 / +0,171); 23 ET'siz hastada uydurma 12'den 3'e indi.
- Evre 4'te kazanç yok. Kaçırılan 4 ET'nin ikisi 0,01 cm³'ten, diğer ikisi 1,2 cm³'ten küçük.
- TC ve üç bölgeli ortalama (UCSF 0,690 / 0,839) **başarı sayılmaz**: v3 başka bir etiket tanımıyla eğitildi. Aynı nedenle kendi 55 hastamızda TC 0,874'ten 0,744'e düşmüş görünür; bu testin düşük evreli hastalarının maskeleri eski tanımla çizilmiştir.
- v4.2'nin "çekirdek" hacmi v3'ünkiyle aynı şeyi ölçmez: kontrast tutmayan tümör artık çekirdekte değil, tüm tümörün içindedir.

Aralıklar hasta bazında eşleştirilmiş bootstrap'tır; 5. şartın ve UTSW alt grubunun aralığı sonuç görüldükten sonra hesaplandı. Dosyalar: `test/karar_v42.json`; `test/` içinde `v4` adlı klasörler v4.2 modelidir. `kapi/`: testi açmaya izin veren doğrulama ölçümü. Model: SHA-256 `f82218c4934261a8e172e2541a44f5985482845b0be20679c34cf12f88281f54`, depoda değildir.
