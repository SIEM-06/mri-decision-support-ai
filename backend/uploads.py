"""Receive the many files of a hospital study straight into one folder.

FastAPI's own form reader stops at 1000 files (a study easily has more), keeps small files in memory and puts
large ones in the system's temporary folder. Raw scans show the face and carry the patient's name, so here they
are written only to the folder the caller made and will delete. The names the files had are never used on disk:
they are kept in memory, for the screen.
"""

from __future__ import annotations

from pathlib import Path
from typing import BinaryIO

from python_multipart.exceptions import FormParserError
from python_multipart.multipart import MultipartParser, parse_options_header
from starlette.requests import Request

from backend.cases import CaseError
from src.patience import patiently
from src.prep.dicom import MAX_FILE_BYTES, unpack_zip

MAX_FILES = 20_000
MAX_ZIPS = 10
MAX_HEADER_BYTES = 8 * 1024         # name and type of one file
MAX_FIELD_BYTES = 1024              # a plain form field such as "format"
MAX_FIELDS = 20


class _Receiver:
    """Callbacks for the multipart parser. Every file goes to ``folder`` as 000001.bin, 000002.bin, ..."""

    def __init__(self, folder: Path):
        self.folder = folder
        self.names: dict[Path, str] = {}
        self.fields: dict[str, str] = {}
        self.finished = False
        self._out: BinaryIO | None = None
        self._start_part()

    def _start_part(self) -> None:
        self._header_name, self._header_value = b"", b""
        self._headers: dict[bytes, bytes] = {}
        self._header_bytes = 0
        self._field = ""
        self._value = b""
        self._written = 0

    def _header(self, more: bytes) -> bytes:
        self._header_bytes += len(more)
        if self._header_bytes > MAX_HEADER_BYTES:
            raise CaseError("Gönderilen form okunamadı.")
        return more

    def header_field(self, data: bytes, start: int, end: int) -> None:
        self._header_name += self._header(data[start:end])

    def header_value(self, data: bytes, start: int, end: int) -> None:
        self._header_value += self._header(data[start:end])

    def header_end(self) -> None:
        self._headers[self._header_name.lower()] = self._header_value
        self._header_name, self._header_value = b"", b""

    def headers_finished(self) -> None:
        _, options = parse_options_header(self._headers.get(b"content-disposition"))
        self._field = options.get(b"name", b"").decode("utf-8", "replace")
        if b"filename" not in options:
            if len(self.fields) >= MAX_FIELDS:
                raise CaseError("Gönderilen form okunamadı.")
            return
        if self._field != "files":
            raise CaseError("Dosyalar \"files\" alanıyla gönderilmeli.")
        if len(self.names) >= MAX_FILES:
            raise CaseError(f"Çok fazla dosya seçildi (en fazla {MAX_FILES}). Yalnızca bu çekimin klasörünü seç.")
        path = self.folder / f"{len(self.names) + 1:06d}.bin"
        self.names[path] = options[b"filename"].decode("utf-8", "replace").replace("\\", "/")
        self._out = open(path, "xb")

    def part_data(self, data: bytes, start: int, end: int) -> None:
        self._written += end - start
        if self._out is None:
            if self._written > MAX_FIELD_BYTES:
                raise CaseError("Gönderilen form okunamadı.")
            self._value += data[start:end]
            return
        if self._written > MAX_FILE_BYTES:
            raise CaseError("Dosyalardan biri çok büyük.")
        self._out.write(data[start:end])

    def part_end(self) -> None:
        if self._out is None:
            self.fields[self._field] = self._value.decode("utf-8", "replace")
        self.close()

    def end(self) -> None:
        self.finished = True

    def close(self) -> None:
        if self._out is not None:
            out, self._out = self._out, None
            out.close()


async def receive_files(request: Request, folder: Path) -> tuple[dict[Path, str], dict[str, str]]:
    """Write the ``files`` of a multipart request to ``folder``: ({path: name it had, with its folders if the browser told them}, the other fields).

    On any error the caller must delete ``folder``; nothing is written anywhere else.
    """
    kind, options = parse_options_header(request.headers.get("content-type"))
    if kind != b"multipart/form-data" or not options.get(b"boundary"):
        raise CaseError("Dosya gönderilmedi.")
    receiver = _Receiver(folder)
    parser = MultipartParser(options[b"boundary"], {
        "on_part_begin": receiver._start_part, "on_part_data": receiver.part_data, "on_part_end": receiver.part_end,
        "on_header_field": receiver.header_field, "on_header_value": receiver.header_value,
        "on_header_end": receiver.header_end, "on_headers_finished": receiver.headers_finished,
        "on_end": receiver.end,
    })
    try:
        async for chunk in request.stream():
            parser.write(chunk)
        parser.finalize()
    except FormParserError:
        raise CaseError("Gönderilen form okunamadı.") from None
    finally:
        receiver.close()
    if not receiver.finished:
        raise CaseError("Yükleme yarıda kesildi. Yeniden dene.")
    if not receiver.names:
        raise CaseError("Dosya gönderilmedi.")
    return receiver.names, receiver.fields


def _kind(path: Path) -> str:
    """"zip", "rar", "7z", "nii.gz", "nii" or "dcm" from the first bytes; the name says nothing reliable."""
    with open(path, "rb") as f:
        head = f.read(352)
    if head[:4] == b"PK\x03\x04" or head[:4] == b"PK\x05\x06":
        return "zip"
    if head[:6] == b"Rar!\x1a\x07":
        return "rar"
    if head[:6] == b"7z\xbc\xaf\x27\x1c":
        return "7z"
    if head[:2] == b"\x1f\x8b":
        return "nii.gz"
    if head[344:347] == b"n+1" or head[4:7] == b"n+2":
        return "nii"
    return "dcm"


def sort_files(folder: Path, names: dict[Path, str]) -> tuple[Path, dict[Path, str]]:
    """Unpack ZIPs and separate the formats: (folder with the DICOM files, {NIfTI file: name it had, folders included}).

    Raises PrepError for a ZIP that cannot be opened.
    """
    dicom, nifti = folder / "dicom", folder / "nifti"
    dicom.mkdir()
    nifti.mkdir()
    found = dict(names)
    zips = [path for path in names if _kind(path) == "zip"]
    if len(zips) > MAX_ZIPS:
        raise CaseError(f"En fazla {MAX_ZIPS} ZIP dosyası birlikte açılabilir.")
    for number, path in enumerate(zips):
        inside: dict[Path, str] = {}
        unpack_zip(path, folder / f"zip{number}", inside)
        path.unlink()               # its content is on the disk now; no need to hold it twice
        del found[path]
        found |= inside
    volumes = {}
    for number, (path, name) in enumerate(found.items(), start=1):
        kind = _kind(path)
        target = (nifti if kind in ("nii", "nii.gz") else dicom) / f"{number:06d}.{kind}"
        patiently(path.rename, target)
        if kind in ("nii", "nii.gz"):
            volumes[target] = name
    return dicom, volumes
