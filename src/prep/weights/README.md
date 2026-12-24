# mindgrab.npy

Beyni kafatasından ayıran küçük ağın (MindGrab) ağırlıkları: 146.237 adet float32 sayı (585 KB). Düz bir NumPy dizisidir;
`allow_pickle=False` ile okunur, dosya kod çalıştıramaz. Mimari `src/prep/skullstrip.py` içinde yeniden yazılmıştır.

- **Kaynak:** PyPI'deki `brainchop` 1.2.0 paketi (`brainchop-1.2.0-py3-none-manylinux_2_28_x86_64.whl`), içindeki
  `brainchop_cli/source.tar.gz` → `brainchop-1.2.0/src/models/mindgrab/model.bin`. Sayılar değiştirilmedi, yalnızca `.npy` başlığı eklendi.
- **SHA-256 (sayıların kendisi):** `c9a01490fe2d13acc1515fd019b69db176ebe6f40c9b84aeb77f25acbc2ee0f3`. Paketin kendi
  belgesinde (PKG-INFO, model tablosu) yazan özetle aynıdır; program her açılışta denetler.
- **Lisans:** MIT, hem kod hem ağırlık. Paketteki `THIRD_PARTY_NOTICES.md` şöyle der: "All five models' weights were created by
  Sergey Plis (2026) and are MIT licensed: MindGrab (`mindgrab`), ...". Metin aşağıda.
- **Makale:** A. Fani, M. Doan, I. Le, A. Fedorov, M. Hoffmann, C. Rorden, S. Plis. *MindGrab: A spectrally-motivated architecture for
  accessible deep learning in neuroimaging.* NeuroImage 338:122074, 2026. doi:10.1016/j.neuroimage.2026.122074
- **Özgün programdan fark:** Ağ yalnızca kafayı içeren kutuda çalıştırılır (özgün programın `--crop` seçeneğine benzer) ve
  sonuç doğrusal örneklemeyle geri taşınır. Özgün programın çıktısıyla bit düzeyinde karşılaştırma yapılmadı.

```
MIT License

Copyright (c) 2024-2026 spikedoanz, Sergey Plis

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
