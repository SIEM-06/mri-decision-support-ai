"""Start the local server:  python -m backend  [--port 8000] [--no-browser]"""

from __future__ import annotations

import argparse
import json
import socket
import sys
import threading
import time
import urllib.request
import webbrowser

from backend import __version__
from backend.folder_lock import CASES_DIR, FolderInUse, cloud_service, lock_folder

HOST = "127.0.0.1"      # this computer only: the server is not reachable from the network
VC_REDIST = "https://aka.ms/vs/17/release/vc_redist.x64.exe"
PORTS = range(8000, 8010)       # tried in this order when the user names none


def port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(1)
        return probe.connect_ex((HOST, port)) == 0


def can_listen(port: int) -> bool:
    """False for a port that nobody answers on but that is still not free (Windows reserves whole ranges)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        if sys.platform != "win32":     # as the server does it: a port that was in use a moment ago is free
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((HOST, port))
            return True
        except OSError:
            return False


def find_port(wanted: int | None) -> tuple[int | None, str | None]:
    """(the port to use, version of the NeuraScan that already answers there or None). (None, None): no port is free."""
    for port in PORTS if wanted is None else [wanted]:
        if port_in_use(port):
            running = running_version(f"http://{HOST}:{port}")
            if running is not None:
                return port, running
        elif can_listen(port):
            return port, None
    return None, None


def running_version(url: str) -> str | None:
    """Version of the NeuraScan that answers there ("" = older than 3.0, which did not say), or None: another program."""
    try:
        # No proxy: a company proxy setting must not redirect a request to our own machine.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"{url}/api/model", timeout=5) as answer:
            info = json.load(answer)
            return str(info.get("app_version") or "") if "available" in info else None
    except (OSError, ValueError, AttributeError, TypeError):
        return None


def wait_until_ready(port: int) -> bool:
    """Up to a minute; the first start after an installation is slow."""
    for _ in range(120):
        if port_in_use(port):
            return True
        time.sleep(0.5)
    return False


def open_when_ready(port: int, url: str) -> None:
    if wait_until_ready(port):
        webbrowser.open(url)


def already_open(running_port: int | None, port: int, browser: bool) -> int:
    """Another copy has the case folder open: show that one, or say where it is. Returns the exit code."""
    if running_port and running_port != port and running_version(f"http://{HOST}:{running_port}") == __version__:
        print(f"NeuraScan zaten çalışıyor: http://{HOST}:{running_port}")
        if browser:
            webbrowser.open(f"http://{HOST}:{running_port}")
        return 0
    if running_port == port:        # it does not answer yet, so it was started a moment ago
        print("NeuraScan zaten açılıyor, hazır olması bekleniyor...", flush=True)
        if wait_until_ready(port):
            if browser:
                webbrowser.open(f"http://{HOST}:{port}")
            return 0
    where = f" (adresi: http://{HOST}:{running_port})" if running_port else ""
    print(f"NeuraScan bu bilgisayarda zaten açık{where}. İki kopya aynı vakaları bozabileceği için ikincisi "
          "başlatılmadı. Açık olanı kullan ya da önce onu kapat.")
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description="NeuraScan yerel sunucusu")
    parser.add_argument("--port", type=int, help="verilmezse 8000 ya da ondan sonraki ilk boş port")
    parser.add_argument("--no-browser", action="store_true", help="Tarayıcıyı otomatik açma")
    args = parser.parse_args()
    # An old Windows console cannot print every Turkish letter; print "?" instead of stopping.
    sys.stdout.reconfigure(errors="replace")
    port, running = find_port(args.port)
    if port is None:
        print(f"{args.port} numaralı port başka bir program tarafından kullanılıyor ya da Windows'a ayrılmış. "
              f"Şunu dene: python -m backend --port {args.port + 1}" if args.port else
              f"{PORTS[0]} ile {PORTS[-1]} arasındaki bütün portlar dolu. Şunu dene: python -m backend --port 8765")
        return 1
    url = f"http://{HOST}:{port}"

    if running is not None:
        if running != __version__:      # after an update: its old code would answer the new page
            print(f"NeuraScan'in başka bir sürümü ({running or 'eski'}) hâlâ açık. Önce onun penceresini kapat, sonra "
                  f"yeniden başlat; o zaman yeni sürüm ({__version__}) açılır.")
            return 1
        print(f"NeuraScan zaten çalışıyor: {url}")
        if not args.no_browser:
            webbrowser.open(url)
        return 0

    try:
        lock_folder(CASES_DIR, port)
    except FolderInUse as exc:
        return already_open(exc.port, port, browser=not args.no_browser)

    print("NeuraScan açılıyor...", flush=True)
    try:
        import uvicorn                      # slow imports (torch) only once we know we will start

        from backend.app import create_app
    except ModuleNotFoundError as exc:
        # Started by hand after an update, with the packages of the older version.
        print(f"Gerekli bir paket kurulu değil: {exc.name}. Programı başlatma dosyasıyla aç (Windows: NeuraScan-Baslat.bat, "
              "Linux/macOS: ./baslat.sh) ya da şunu çalıştır: python -m pip install -r requirements.txt")
        return 1
    except (ImportError, OSError) as exc:       # a DLL or .so that is there but cannot be loaded
        print(f"Bir kitaplık yüklenemedi: {str(exc)[:300]}")
        print("Windows'ta en sık neden, eksik Microsoft Visual C++ dosyalarıdır. Şunu kur, bilgisayarı yeniden başlat ve "
              f"tekrar dene: {VC_REDIST}" if sys.platform == "win32" else
              "`.venv` klasörünü silip ./baslat.sh ile yeniden kur; vakaların silinmez.")
        return 1

    if service := cloud_service(CASES_DIR):
        print(f"DİKKAT: NeuraScan klasörü {service} içinde. Vakaların görüntüleri buluta kopyalanır. Programı kapatıp "
              "klasörü eşitlenmeyen bir yere (örneğin C:\\NeuraScan) taşı.", flush=True)
    app = create_app()
    if not args.no_browser:
        threading.Thread(target=open_when_ready, args=(port, url), daemon=True).start()
    print(f"NeuraScan çalışıyor: {url}   (durdurmak için Ctrl+C)", flush=True)
    uvicorn.run(app, host=HOST, port=port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
