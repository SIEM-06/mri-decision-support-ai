"""Fast training data: every patient prepared once, stored cropped on disk, read back in pieces.

Reading and normalising five NIfTI files per patient, every epoch, leaves the
GPU waiting. Here that work is done once per session:

    python -m src.brats.cache --data-dir /path/to/BraTS --cache-dir /tmp/brats_cache --split split.json

For each patient the folder then holds
  <id>.image.npy   float16 (4, h, w, d): normalised scans, cropped to the brain
  <id>.label.npy   uint8 (h, w, d): the expert's labels on the same box
  <id>.json        format version, source files and sizes; written last, so its presence means "complete"
  <id>.points.npz  some voxel positions of each tumour part, to aim the training patches at

The values are the ones ``eval_transforms`` makes (normalised over the whole
scan, before cropping), so training and prediction see the same brightness.
float16 keeps about 3 significant digits, far finer than the noise of an MR scan.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.brats.data import find_cases, load_split, select_cases
from src.brats.model import brain_box
from src.brats.transforms import eval_transforms

logger = logging.getLogger(__name__)

VERSION = 1
# Label values that training patches are aimed at: necrotic core, edema, enhancing.
PARTS = (1, 2, 4)
_POINTS_PER_PART = 4000
# A patch is read this much larger than the training patch, so rotating and
# shrinking it does not pull black corners into view.
MARGIN = 1.25


def _source_facts(case: dict) -> list[list]:
    return [[Path(p).name, os.path.getsize(p)] for p in [*case["image"], case["label"]]]


def is_cached(case: dict, cache_dir: str | Path) -> bool:
    try:
        info = json.loads((Path(cache_dir) / f"{case['case_id']}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return info.get("version") == VERSION and info.get("source") == _source_facts(case)


def _save(path: Path, write) -> None:
    """Write to a temporary name first: a session killed halfway never leaves a half file under the real name."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as fh:
        write(fh)
    tmp.replace(path)


def cache_case(case: dict, cache_dir: str | Path) -> None:
    """Prepare one patient. Does nothing if it is already there."""
    if is_cached(case, cache_dir):
        return
    folder = Path(cache_dir)
    folder.mkdir(parents=True, exist_ok=True)
    data = eval_transforms(with_label=True)({"image": case["image"], "label": case["label"]})
    image, regions = data["image"], data["label"] > 0.5
    # Keep every labelled voxel too, in case an expert drew outside the skull-stripped brain.
    box = brain_box(torch.cat([image, regions.float()]))
    image = image[(slice(None), *box)].numpy().astype(np.float16)
    if not np.isfinite(image).all():
        raise ValueError(f"{case['case_id']}: value out of range after normalisation.")
    core, whole, enhancing = regions[(slice(None), *box)].numpy()
    label = np.zeros(core.shape, dtype=np.uint8)
    label[whole], label[core], label[enhancing] = 2, 1, 4

    rng = np.random.default_rng(0)
    points = {}
    for part in PARTS:
        where = np.argwhere(label == part).astype(np.int16)
        points[str(part)] = where[rng.permutation(len(where))[:_POINTS_PER_PART]]

    case_id = case["case_id"]
    _save(folder / f"{case_id}.image.npy", lambda fh: np.save(fh, image))
    _save(folder / f"{case_id}.label.npy", lambda fh: np.save(fh, label))
    _save(folder / f"{case_id}.points.npz", lambda fh: np.savez(fh, **points))
    info = {"version": VERSION, "source": _source_facts(case), "shape": list(label.shape)}
    _save(folder / f"{case_id}.json", lambda fh: fh.write(json.dumps(info).encode()))


def _cache_one(args) -> str:
    torch.set_num_threads(1)
    cache_case(*args)
    return args[0]["case_id"]


def build_cache(cases: list[dict], cache_dir: str | Path, workers: int = 4) -> None:
    """Prepare all ``cases`` that are not in ``cache_dir`` yet, several at a time."""
    todo = [c for c in cases if not is_cached(c, cache_dir)]
    if not todo:
        return
    logger.info("Preparing %d of %d patients in %s", len(todo), len(cases), cache_dir)
    start = time.time()
    jobs = [(c, str(cache_dir)) for c in todo]
    if workers <= 1:
        finished = map(_cache_one, jobs)
        pool = None
    else:
        import multiprocessing

        # "spawn": forking a process that already uses CUDA or many threads can hang.
        pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"))
        finished = pool.map(_cache_one, jobs)
    try:
        for i, _ in enumerate(finished, 1):
            if i % 25 == 0 or i == len(todo):
                logger.info("  %d/%d patients prepared | %.0fs", i, len(todo), time.time() - start)
    finally:
        if pool is not None:
            pool.shutdown(cancel_futures=True)


def load_cached(case_id: str, cache_dir: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """The cropped (image, label) of one patient, memory-mapped: only the parts you use are read."""
    folder = Path(cache_dir)
    return (np.load(folder / f"{case_id}.image.npy", mmap_mode="r"),
            np.load(folder / f"{case_id}.label.npy", mmap_mode="r"))


def _read_box(volume: np.ndarray, start: np.ndarray, size: np.ndarray) -> np.ndarray:
    """Copy a box out of the last three axes; whatever lies outside the volume is 0."""
    shape = np.array(volume.shape[-3:])
    lo, hi = np.maximum(start, 0), np.minimum(start + size, shape)
    out = np.zeros((*volume.shape[:-3], *size), dtype=volume.dtype)
    if (hi > lo).all():
        source = tuple(slice(a, b) for a, b in zip(lo, hi))
        target = tuple(slice(a, b) for a, b in zip(lo - start, hi - start))
        out[(..., *target)] = volume[(..., *source)]
    return out


class PatchDataset(Dataset):
    """One random patch per patient and epoch, ``MARGIN`` times larger than the training patch.

    With probability ``tumour_crop`` the patch is aimed at the tumour: one of
    the parts the patient has (necrotic core, edema, enhancing) is picked with
    equal chance, then one of its voxels. So a tiny enhancing spot is looked at
    as often as a large edema. Otherwise the position is random.

    Everything random depends only on (seed, epoch, patient), not on which
    worker loads it or on what was loaded before. That makes a resumed run
    continue exactly like an uninterrupted one.
    """

    def __init__(self, case_ids: list[str], cache_dir: str | Path, roi_size, tumour_crop: float, seed: int):
        self.case_ids = list(case_ids)
        self.cache_dir = Path(cache_dir)
        self.roi = np.array(roi_size)
        self.read = np.ceil(self.roi * MARGIN).astype(int)
        self.tumour_crop = tumour_crop
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.case_ids)

    def patch_start(self, case_id: str, shape: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """First voxel of the training patch inside the cropped scan."""
        free = np.maximum(shape - self.roi, 0)
        if rng.random() < self.tumour_crop:
            with np.load(self.cache_dir / f"{case_id}.points.npz") as points:
                parts = [points[k] for k in points.files if len(points[k])]
            if parts:
                part = parts[rng.integers(len(parts))]
                target = part[rng.integers(len(part))].astype(int)
                # The voxel lands anywhere in the middle half of the patch, not always in its centre.
                start = target - (self.roi * rng.uniform(0.25, 0.75, size=3)).astype(int)
                return np.clip(start, 0, free)
        return rng.integers(0, free + 1)

    def __getitem__(self, index: int) -> dict:
        case_id = self.case_ids[index]
        rng = np.random.default_rng([self.seed, self.epoch, index])
        image, label = load_cached(case_id, self.cache_dir)
        start = self.patch_start(case_id, np.array(label.shape), rng) - (self.read - self.roi) // 2
        return {
            "image": torch.from_numpy(_read_box(image, start, self.read)),
            "label": torch.from_numpy(_read_box(label, start, self.read)),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare the training and validation patients once, for fast training.")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--split", required=True, help="split.json; the test patients are not touched")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    split = load_split(args.split)
    build_cache(select_cases(find_cases(args.data_dir), split["train"] + split["val"]), args.cache_dir, args.workers)


if __name__ == "__main__":
    main()
