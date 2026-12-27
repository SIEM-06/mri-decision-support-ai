"""Wait out another program that holds a file for a moment.

Virus scanners, the Windows search index and cloud folders (OneDrive) open every new file right after it was
written. Windows refuses to rename or replace a file that is open, so without a second try a finished analysis
of several minutes could be lost to a scan of a few milliseconds.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")

PAUSES = (0.05, 0.1, 0.2, 0.4, 0.8, 1.5)        # seconds; about 3 in all
_HELD = {5, 32, 33}                             # Windows: access denied, sharing violation, lock violation


def patiently(action: Callable[..., T], *args) -> T:
    """``action(*args)``, tried again for a moment while Windows says that a file is in use."""
    for pause in PAUSES:
        try:
            return action(*args)
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in _HELD:     # a real lack of rights, or not Windows
                raise
            time.sleep(pause)
    return action(*args)
