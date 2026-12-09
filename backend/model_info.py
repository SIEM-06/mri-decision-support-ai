"""Find the model the server should use and describe it honestly to the UI."""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch

from src.brats.data import REGIONS

REAL_MODEL = "best_model.pt"
DEMO_MODEL = "demo_model.pt"


def find_model(models_dir: Path) -> Path | None:
    """Pick the checkpoint: NEURASCAN_MODEL env var, else best_model.pt, else demo_model.pt."""
    override = os.environ.get("NEURASCAN_MODEL")
    if override and Path(override).is_file():
        return Path(override)
    for name in (REAL_MODEL, DEMO_MODEL):
        if (models_dir / name).is_file():
            return models_dir / name
    return None


def describe_model(models_dir: Path) -> dict:
    """What the UI shows about the model. Never claims accuracy that was not measured."""
    path = find_model(models_dir)
    if path is None:
        return {"available": False, "is_demo": False, "name": None, "epoch": None,
                "test_dice": None, "test_cases": None}

    info = {"available": True, "is_demo": path.name == DEMO_MODEL, "name": path.name,
            "epoch": None, "test_dice": None, "test_cases": None}
    try:
        info["epoch"] = torch.load(path, map_location="cpu", weights_only=True).get("epoch")
    except Exception:  # an unreadable file is reported at analysis time, not here
        pass

    # Held-out test scores written by `python -m src.brats.evaluate`, copied next to the model.
    summary_path = path.parent / "test_summary.json"
    if summary_path.is_file() and not info["is_demo"]:
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            info["test_dice"] = {r: float(summary["dice"][r]["mean"]) for r in REGIONS}
            info["test_cases"] = summary.get("num_cases")
        except (KeyError, ValueError, TypeError):
            pass
    return info
