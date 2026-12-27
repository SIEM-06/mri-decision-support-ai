#!/usr/bin/env bash
# NeuraScan'i başlatır. İlk açılışta sanal ortamı kurar; paketleri yalnızca requirements.txt değişince yükler.
#   ./baslat.sh [--port 8000] [--no-browser]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
PY=.venv/bin/python

# pip'in çalışması da aranır: yarıda kesilen bir kurulumda python var, pip yoktur. Bir kez açılamaması yetmez: dosya o an
# başka bir programca tutuluyor olabilir ("text file busy") ve çalışan bir ortamı silmek yeniden internet ister.
works() {
    [ -x "$PY" ] || return 1
    local version
    for pause in 1 1 0; do
        if version=$("$PY" -m pip --version 2>/dev/null); then
            # Paketleri bir kez kurulmuş ortam korunur, Python sürümü ne olursa olsun. Kurulumu hiç bitmemiş ortam
            # desteklenmeyen bir Python ile yapıldıysa ("... (python 3.14)") baştan kurulur.
            [[ -f .venv/kurulu-requirements.txt || "$version" != *"(python "* || "$version" =~ \(python\ 3\.1[123]\) ]]
            return
        fi
        sleep "$pause"
    done
    return 1
}

if ! works; then
    # 3.14 ve sonrası olmaz: DICOM paketlerinden pyjpegls'in o sürümler için hazır dosyası yok.
    FOUND=""
    for candidate in python3.13 python3.12 python3.11 python3; do
        if "$candidate" -c 'import sys; sys.exit(not (3, 11) <= sys.version_info[:2] <= (3, 13))' >/dev/null 2>&1; then
            FOUND=$candidate
            break
        fi
    done
    if [ -z "$FOUND" ]; then
        echo "Uygun bir Python bulunamadı. Python 3.13 kur (3.11 ve 3.12 de olur; 3.14 ve sonrası henüz olmaz): https://www.python.org/downloads/" >&2
        exit 1
    fi
    echo "Sanal ortam hazırlanıyor..."
    "$FOUND" -m venv --clear .venv
fi

if ! cmp -s requirements.txt .venv/kurulu-requirements.txt; then
    echo "Paketler yükleniyor. İlk kurulumda ve güncellemeden sonra bir kez yapılır; birkaç dakika sürer, internet gerekir..."
    "$PY" -m pip install --disable-pip-version-check -r requirements.txt || {
        echo "Paketler yüklenemedi. İnternet bağlantını kontrol et. NeuraScan başka bir pencerede açıksa önce onu kapat." >&2
        exit 1
    }
    cp requirements.txt .venv/kurulu-requirements.txt
fi

exec "$PY" -m backend "$@"
