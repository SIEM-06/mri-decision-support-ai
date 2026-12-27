"""Find the model the server should use and describe it honestly to the UI."""

from __future__ import annotations

import json
import logging
import os
from functools import lru_cache
from pathlib import Path

import torch

from backend.provenance import sha256_file
from src.brats.data import REGIONS
from src.brats.model import inference_options
from src.brats.postprocess import postprocess_limits

logger = logging.getLogger(__name__)

REAL_MODEL = "best_model.pt"
DEMO_MODEL = "demo_model.pt"
RESULTS = Path(__file__).resolve().parent.parent / "results"
NO_SCORES = {"test_dice": None, "test_hd95": None, "test_cases": None, "test_stats": None, "test_unverified": False,
             "external": None}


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


def _read_json(path: Path) -> dict:
    """The object in a JSON file, or {} when it is missing or broken."""
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return content if isinstance(content, dict) else {}


@lru_cache(maxsize=8)
def _stats(csv_path: Path, _mtime_ns: int) -> dict | None:
    from src.brats.test_stats import test_stats     # imported here: only needed when there is a CSV

    try:
        return test_stats(csv_path)
    except (OSError, ValueError, KeyError):
        return None


def _scores_in(folder: Path, verified: bool) -> dict:
    """Test scores from ``folder``'s test_summary.json (and per-case CSV), or NO_SCORES."""
    summary = _read_json(folder / "test_summary.json")
    try:
        scores = {
            "test_dice": {r: float(summary["dice"][r]["mean"]) for r in REGIONS},
            "test_hd95": _hd95_means(summary),
            "test_cases": summary.get("num_cases"),
            "test_stats": None,
            "test_unverified": not verified,
            "external": None,
        }
    except (KeyError, ValueError, TypeError):
        return dict(NO_SCORES)
    table = folder / "test_per_case.csv"
    if verified and table.is_file():
        scores["test_stats"] = _stats(table, table.stat().st_mtime_ns)
    return scores


def _external_result(run: Path, sha256: str) -> dict | None:
    """Mean Dice on another hospital's patients (results/<run>/external_*/), if it is complete and of these weights."""
    for path in sorted(run.glob("external_*/external_summary.json")):
        summary = _read_json(path)
        try:
            group = summary["groups"][summary["primary_group"]]
            if summary["complete"] is True and summary["checkpoint_sha256"] == sha256:
                return {"cases": int(group["num_cases"]), "dice_mean": float(group["dice_mean"]["mean"]),
                        "dice": {r: float(group["dice"][r]["mean"]) for r in REGIONS}}
        except (KeyError, TypeError, ValueError):
            continue
    return None


def published_scores(sha256: str, results_dir: Path = RESULTS) -> dict | None:
    """Scores from results/<run>/, if that run's model.json names exactly these weights."""
    for card in sorted(results_dir.glob("*/model.json")):
        if _read_json(card).get("sha256") == sha256:
            return {**_scores_in(card.parent, verified=True), "external": _external_result(card.parent, sha256)}
    return None


def _test_scores(path: Path, sha256: str, results_dir: Path) -> dict:
    """Scores are only shown for the weights they were measured on.

    A summary beside the weights is accepted when its checkpoint_sha256 matches, refused when it names other
    weights, and shown with test_unverified when it names none (files from before the hash was recorded).
    """
    published = published_scores(sha256, results_dir)
    if published:
        return published
    measured_on = _read_json(path.parent / "test_summary.json").get("checkpoint_sha256")
    if measured_on and measured_on != sha256:
        return dict(NO_SCORES)
    return _scores_in(path.parent, verified=bool(measured_on))


@lru_cache(maxsize=4)
def _checkpoint_facts(path: Path, _mtime_ns: int, _size: int) -> dict:
    """What is inside the file. Reading it takes a moment, so it is remembered until the file changes."""
    facts = {"sha256": sha256_file(path), "epoch": None, "settings": {}, "supports_missing": False, "readable": False}
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        facts["epoch"] = ckpt.get("epoch")
        config = ckpt["config"]
        limits = postprocess_limits(config)
        facts["supports_missing"] = bool(config.get("supports_missing", False))
        # The same two functions predict_case asks, so this is what really runs.
        facts["settings"] = {"roi_size": list(config["roi_size"]), "init_filters": config["init_filters"],
                             "inference": inference_options(config), **limits}
        facts["readable"] = bool(ckpt["model_state"])
    except Exception as exc:  # noqa: BLE001 - half copied, a web page saved as .pt, ...: PyTorch raises many types
        logger.warning("Cannot read %s: %s", path.name, type(exc).__name__)
    return facts


def checkpoint_settings(path: Path) -> dict:
    """The settings one analysis runs with (saved in the case's provenance)."""
    stat = path.stat()
    # tta: predict_case's default; the server never changes it.
    return {**_checkpoint_facts(path, stat.st_mtime_ns, stat.st_size)["settings"], "tta": False}


def _missing(problem: str | None = None) -> dict:
    return {"available": False, "problem": problem, "is_demo": False, "name": None, "epoch": None, "sha256": None,
            "supports_missing": False, **NO_SCORES}


def describe_model(models_dir: Path, results_dir: Path = RESULTS) -> dict:
    """What the UI shows about the model. Never claims accuracy that was not measured."""
    path = find_model(models_dir)
    if path is None:
        return _missing()
    stat = path.stat()
    facts = _checkpoint_facts(path, stat.st_mtime_ns, stat.st_size)
    if not facts["readable"]:
        return _missing(f"Model dosyası ({path.name}, {stat.st_size / 1e6:.0f} MB) okunamıyor; yarım kopyalanmış ya da "
                        "bozuk olabilir. Dosyayı models/ klasörüne yeniden kopyala ve sayfayı yenile.")
    is_demo = path.name == DEMO_MODEL
    scores = dict(NO_SCORES) if is_demo else _test_scores(path, facts["sha256"], results_dir)
    return {"available": True, "problem": None, "is_demo": is_demo, "name": path.name,
            "epoch": facts["epoch"], "sha256": facts["sha256"],
            "supports_missing": facts["supports_missing"], **scores}
