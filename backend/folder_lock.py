"""One running NeuraScan per case folder.

At its start the program marks analyses that say "running" as interrupted. A second copy on the same folder would
do that to an analysis the first copy is still working on. So the first copy locks a small file in the folder.
The operating system holds the lock and drops it when the program ends in any way, also in a crash; the file itself
may stay behind and means nothing.
"""

from __future__ import annotations

import os
from pathlib import Path

CASES_DIR = Path(__file__).resolve().parent.parent / "data" / "cases"
LOCK_NAME = ".kilit"
# Windows locks a range of bytes and then refuses to read them. The range may lie past the end of the file,
# so the port number at the start stays readable for the second copy.
_WINDOWS_OFFSET = 1 << 30

_held: dict[Path, object] = {}      # folder -> open lock file; closing the file would give the lock away


# How the folders of the usual cloud services are called, in lower case.
_CLOUD = {"onedrive": "OneDrive", "dropbox": "Dropbox", "google drive": "Google Drive", "googledrive": "Google Drive",
          "my drive": "Google Drive", "drive'ım": "Google Drive", "icloud": "iCloud", "mobile documents": "iCloud",
          "yandex.disk": "Yandex Disk", "yandexdisk": "Yandex Disk"}


def cloud_service(folder: Path) -> str | None:
    """The cloud service that would copy this folder to its servers, or None.

    The program itself sends nothing anywhere, but Windows likes to keep the desktop inside OneDrive.
    """
    folder = Path(folder).resolve()
    for name in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial"):
        root = os.environ.get(name)
        if root and folder.is_relative_to(Path(root).resolve()):
            return "OneDrive"
    for part in folder.parts:
        for start, service in _CLOUD.items():
            if part.lower().startswith(start):
                return service
    return None


class FolderInUse(RuntimeError):
    """Another program has this case folder open. ``port`` is where it answers, None if not known."""

    def __init__(self, port: int | None):
        super().__init__("Vaka klasörü şu an açık olan başka bir NeuraScan tarafından kullanılıyor.")
        self.port = port


def _try_lock(file) -> None:
    """Raises OSError when another process holds the lock."""
    if os.name == "nt":
        import msvcrt

        file.seek(_WINDOWS_OFFSET)
        msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def _read_port(path: Path) -> int | None:
    try:
        return int(path.read_bytes()[:10])
    except (OSError, ValueError):       # the other copy is just writing it
        return None


def lock_folder(folder: Path, port: int | None = None) -> None:
    """Lock ``folder`` until this process ends, or raise FolderInUse. Asking again in one process is fine."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    folder = folder.resolve()
    if folder in _held:
        return
    path = folder / LOCK_NAME
    file = open(path, "a+b", buffering=0)
    try:
        _try_lock(file)
    except (BlockingIOError, PermissionError):
        file.close()
        raise FolderInUse(_read_port(path)) from None
    except OSError:
        pass        # some network drives cannot lock at all; working without the lock beats not starting
    _held[folder] = file
    file.truncate(0)
    if port is not None:
        file.write(str(port).encode())
