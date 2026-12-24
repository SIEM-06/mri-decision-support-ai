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
from backend.folder_lock import CASES_DIR, FolderInUse, lock_folder

HOST = "127.0.0.1"      # this computer only: the server is not reachable from the network


def port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(1)
        return probe.connect_ex((HOST, port)) == 0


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
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="Tarayıcıyı otomatik açma")
    args = parser.parse_args()
    # An old Windows console cannot print every Turkish letter; print "?" instead of stopping.
    sys.stdout.reconfigure(errors="replace")
    url = f"http://{HOST}:{args.port}"

    if port_in_use(args.port):
        running = running_version(url)
        if running is None:
            print(f"{args.port} numaralı port başka bir program tarafından kullanılıyor. "
                  f"Şunu dene: python -m backend --port {args.port + 1}")
            return 1
        if running != __version__:      # after an update: its old code would answer the new page
            print(f"NeuraScan'in başka bir sürümü ({running or 'eski'}) hâlâ açık. Önce onun penceresini kapat, sonra "
                  f"yeniden başlat; o zaman yeni sürüm ({__version__}) açılır.")
            return 1
        print(f"NeuraScan zaten çalışıyor: {url}")
        if not args.no_browser:
            webbrowser.open(url)
        return 0

    try:
        lock_folder(CASES_DIR, args.port)
    except FolderInUse as exc:
        return already_open(exc.port, args.port, browser=not args.no_browser)

    print("NeuraScan açılıyor...", flush=True)
    try:
        import uvicorn                      # slow imports (torch) only once we know we will start

        from backend.app import create_app
    except ModuleNotFoundError as exc:
        # Started by hand after an update, with the packages of the older version.
        print(f"Gerekli bir paket kurulu değil: {exc.name}. Programı başlatma dosyasıyla aç (Windows: NeuraScan-Baslat.bat, "
              "Linux/macOS: ./baslat.sh) ya da şunu çalıştır: python -m pip install -r requirements.txt")
        return 1

    app = create_app()
    if not args.no_browser:
        threading.Thread(target=open_when_ready, args=(args.port, url), daemon=True).start()
    print(f"NeuraScan çalışıyor: {url}   (durdurmak için Ctrl+C)", flush=True)
    uvicorn.run(app, host=HOST, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
