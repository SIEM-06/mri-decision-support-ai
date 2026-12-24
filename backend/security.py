"""Keep other web sites out of the local server.

The server listens on 127.0.0.1 only, but any page open in the same browser can still send requests to it.
Two tricks matter:

* A site can point its own name at 127.0.0.1 (DNS rebinding) and then read everything. The Host header still
  carries that site's name, so TrustedHostMiddleware (added in app.py) refuses it.
* A site can *send* a form or fetch() to us without being able to read the answer; that is enough to upload or
  delete. Browsers mark such requests with Origin / Sec-Fetch-Site, which is checked here.
"""

from __future__ import annotations

import re

from starlette.datastructures import Headers, MutableHeaders
from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse

ALLOWED_HOSTS = ["127.0.0.1", "localhost", "testserver"]    # "testserver" is what the test client calls itself

# What the page itself may load. NiiVue (the viewer) compiles a small WebAssembly module, reads data: and blob:
# URLs and starts no worker of its own. Inline *styles* are allowed for the legend colours, inline scripts are not.
PAGE_POLICY = "; ".join([
    "default-src 'none'",
    "script-src 'self' 'wasm-unsafe-eval'",
    "style-src 'self' 'unsafe-inline'",
    "img-src 'self' data: blob:",
    "font-src 'self' data:",
    "connect-src 'self' data: blob:",
    "worker-src 'self' blob:",
    "base-uri 'none'",
    "form-action 'self'",
    "frame-ancestors 'none'",
])
# Chrome shows a PDF with its own built-in page; a strict policy on the file would block that page.
FILE_POLICY = "frame-ancestors 'none'"
SAFE_METHODS = ("GET", "HEAD", "OPTIONS")


def _is_foreign(headers: Headers) -> bool:
    """True when a browser says the request comes from a page that is not ours."""
    if headers.get("sec-fetch-site", "").lower() == "cross-site":
        return True
    origin = headers.get("origin")
    # No Origin header: not a browser page (e.g. a script the user runs), which has no need to trick us.
    return origin is not None and origin.lower() != f"http://{headers.get('host', '').lower()}"


class LocalOnlyMiddleware:
    """Refuse foreign writes and oversized bodies; add the security headers to every answer."""

    def __init__(self, app, max_body_bytes: int, large_paths: str = "(?!)", large_body_bytes: int = 0):
        """``large_paths``: pattern of the addresses that take a whole hospital study, up to ``large_body_bytes``."""
        self.app = app
        self.max_body_bytes = max_body_bytes
        self.large_paths, self.large_body_bytes = re.compile(large_paths), large_body_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = Headers(scope=scope)

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                self._add_headers(scope["path"], MutableHeaders(scope=message))
            await send(message)

        if scope["method"] not in SAFE_METHODS and _is_foreign(headers):
            answer = JSONResponse({"detail": "Bu istek başka bir siteden geldi; reddedildi."}, 403)
            return await answer(scope, receive, send_with_headers)
        limit = self.large_body_bytes if self.large_paths.fullmatch(scope["path"]) else self.max_body_bytes
        length = headers.get("content-length", "")
        if length.isdigit() and int(length) > limit:
            answer = JSONResponse({"detail": "Gönderilen dosyalar çok büyük."}, 413)
            return await answer(scope, receive, send_with_headers)

        received = 0

        async def counted_receive():
            """The same limit for requests that do not announce their length."""
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > limit:
                raise HTTPException(413, "Gönderilen dosyalar çok büyük.")
            return message

        await self.app(scope, counted_receive, send_with_headers)

    @staticmethod
    def _add_headers(path: str, headers: MutableHeaders) -> None:
        is_pdf = headers.get("content-type", "").startswith("application/pdf")
        headers["Content-Security-Policy"] = FILE_POLICY if is_pdf else PAGE_POLICY
        headers["X-Content-Type-Options"] = "nosniff"
        headers["Referrer-Policy"] = "no-referrer"
        headers["Cross-Origin-Resource-Policy"] = "same-origin"
        # Patient data is never cached. Page files are re-checked each time, so an update shows immediately.
        headers.setdefault("Cache-Control", "no-store" if path.startswith("/api/") else "no-cache")
