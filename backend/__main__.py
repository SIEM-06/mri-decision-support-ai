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

HOST = "127.0.0.1"      # this computer only: the server is not reachable from the network


def port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(1)
        return probe.connect_ex((HOST, port)) == 0


def is_neurascan(url: str) -> bool:
    """Is the program already answering there NeuraScan?"""
    try:
        # No proxy: a company proxy setting must not redirect a request to our own machine.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"{url}/api/model", timeout=5) as answer:
            return "available" in json.load(answer)
    except (OSError, ValueError):
        return False


def open_when_ready(port: int, url: str) -> None:
    for _ in range(120):
        if port_in_use(port):
            webbrowser.open(url)
            return
        time.sleep(0.5)


def main() -> int:
    parser = argparse.ArgumentParser(description="NeuraScan yerel sunucusu")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="Tarayıcıyı otomatik açma")
    args = parser.parse_args()
    # An old Windows console cannot print every Turkish letter; print "?" instead of stopping.
    sys.stdout.reconfigure(errors="replace")
    url = f"http://{HOST}:{args.port}"

    # Checked before the store is opened: a second copy would take the first one's running analyses
    # for leftovers of a crash and mark them as failed.
    if port_in_use(args.port):
        if not is_neurascan(url):
            print(f"{args.port} numaralı port başka bir program tarafından kullanılıyor. "
                  f"Şunu dene: python -m backend --port {args.port + 1}")
            return 1
        print(f"NeuraScan zaten çalışıyor: {url}")
        if not args.no_browser:
            webbrowser.open(url)
        return 0

    print("NeuraScan açılıyor...", flush=True)
    import uvicorn                          # slow imports (torch) only once we know we will start

    from backend.app import create_app

    app = create_app()
    if not args.no_browser:
        threading.Thread(target=open_when_ready, args=(args.port, url), daemon=True).start()
    print(f"NeuraScan çalışıyor: {url}   (durdurmak için Ctrl+C)", flush=True)
    uvicorn.run(app, host=HOST, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
