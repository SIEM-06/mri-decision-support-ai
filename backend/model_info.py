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


def _hd95_means(summary: dict) -> dict | None:
    """Mean HD95 (mm) per region, if the summary has it.

    Summaries written before HD95 was added have no "hd95" key; a region with
    no defined HD95 value has mean null. Both give None for that part, never
    a made-up number.
    """
    try:
        hd95 = summary["hd95"]
        means = {r: hd95[r]["mean"] for r in REGIONS}
    except (KeyError, TypeError):
        return None
    return {r: (None if v is None else float(v)) for r, v in means.items()}


def describe_model(models_dir: Path) -> dict:
    """What the UI shows about the model. Never claims accuracy that was not measured."""
    path = find_model(models_dir)
    if path is None:
        return {"available": False, "is_demo": False, "name": None, "epoch": None,
                "test_dice": None, "test_hd95": None, "test_cases": None}

    info = {"available": True, "is_demo": path.name == DEMO_MODEL, "name": path.name,
            "epoch": None, "test_dice": None, "test_hd95": None, "test_cases": None}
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
            info["test_hd95"] = _hd95_means(summary)
        except (KeyError, ValueError, TypeError, AttributeError):
            pass
    return info
