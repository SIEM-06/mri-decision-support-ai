"""Where a result came from: which weights, which code, which input files.

Saved with every analysis, so a number in a report can be traced back and repeated.
"""

from __future__ import annotations

import hashlib
import platform
import subprocess
from functools import lru_cache
from importlib import metadata
from pathlib import Path

from backend import __version__
from src.brats.data import MODALITIES
from src.brats.model import pick_device

ROOT = Path(__file__).resolve().parent.parent
LIBRARIES = ("torch", "monai", "numpy", "scipy", "nibabel")
PREPARATION_LIBRARIES = ("SimpleITK", "pydicom", "numpy", "scipy", "nibabel", "torch")


def sha256_file(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@lru_cache(maxsize=1)
def git_commit() -> str | None:
    """The commit this code was started from ("-dirty" = with unsaved changes), or None without git."""
    if not (ROOT / ".git").exists():        # e.g. downloaded as a ZIP
        return None
    try:
        result = subprocess.run(
            ["git", "-C", str(ROOT), "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"],
            capture_output=True, text=True, timeout=10, check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def _version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def library_versions(names: tuple[str, ...] = LIBRARIES) -> dict:
    return {"python": platform.python_version()} | {name: _version(name) for name in names}


def describe_run(case_dir: Path, model_sha256: str, settings: dict) -> dict:
    """The ``provenance`` field of a case. ``input_sha256`` is of the stored files, so it can be re-checked later."""
    return {
        "model_sha256": model_sha256,
        "app_version": __version__,
        "git_commit": git_commit(),
        "libraries": library_versions(),
        "device": str(pick_device()),
        "settings": dict(settings),
        "input_sha256": {m: sha256_file(case_dir / f"{m}.nii.gz") for m in MODALITIES
                         if (case_dir / f"{m}.nii.gz").is_file()},
    }
