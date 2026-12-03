"""Start the local server:  python -m backend  [--port 8000] [--no-browser]"""

from __future__ import annotations

import argparse
import threading
import webbrowser

import uvicorn

from backend.app import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description="NeuraScan yerel sunucusu")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="Tarayıcıyı otomatik açma")
    args = parser.parse_args()

    url = f"http://127.0.0.1:{args.port}"
    if not args.no_browser:
        threading.Timer(1.2, webbrowser.open, args=(url,)).start()
    print(f"NeuraScan çalışıyor: {url}   (durdurmak için Ctrl+C)")
    # 127.0.0.1 only: the server is not reachable from other machines on the network.
    uvicorn.run(create_app(), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
