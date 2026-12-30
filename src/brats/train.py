"""Train the 3D SegResNet on BraTS.

    python -m src.brats.train --data-dir /path/to/BraTS2020_TrainingData --out-dir runs/segresnet

Each epoch:
  1. every training patient is loaded, a random 3D patch is cut out, and the
     model's prediction is compared with the expert mask (Dice loss);
  2. the weights are nudged to reduce that loss (backpropagation + Adam);
  3. every validation patient is segmented in full and scored with Dice;
  4. if the validation score is the best so far, the weights are saved as
     ``best_model.pt``.

Test patients are never loaded here. Use ``src.brats.evaluate`` for them.

Without further options this is the recipe of the published v2 model.
``--recipe v3`` switches on the newer one (docs/MODEL_EGITIMI.md explains why
each part is there); it needs ``--cache-dir`` and can use several GPUs:

    torchrun --standalone --nproc-per-node 2 -m src.brats.train --recipe v3 \
        --data-dir ... --out-dir runs/v3 --cache-dir /tmp/brats_cache --fit-hours 14 --max-hours 8 --resume
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import math
import os
import time
from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from monai.data import DataLoader, Dataset
from monai.losses import DiceLoss
from monai.utils import set_determinism

from src.brats.augment import augment_batch
from src.brats.cache import PatchDataset, build_cache, load_cached
from src.brats.data import MODALITIES, REGIONS, brats_labels_to_regions, find_cases, load_split, save_split, select_cases, split_cases
from src.brats.metrics import dice_per_region
from src.brats.model import build_model, inference_options, pick_device, predict_regions, save_checkpoint
from src.brats.transforms import eval_transforms, train_transforms

logger = logging.getLogger(__name__)

# What ``--recipe v3`` sets. Any of these can still be given on the command line.
RECIPES = {
    "v2": {},
    "v3": dict(init_filters=32, batch_size=2, lr=2e-4, epochs=600, loss="dice_ce", modality_dropout=0.5,
               strong_augment=True, tumour_crop=0.67, ema_decay=0.999, warmup_epochs=5, val_every=5),
}
# With ``fit_hours`` the speed is measured during the first epochs, then the schedule is fixed.
PLAN_AFTER = 3


class RegionLoss(torch.nn.Module):
    """How wrong the predicted regions are.

    ``dice``: 1 - Dice, separately for every patch and region (the v2 recipe).
    Unlike plain per-voxel accuracy it is not fooled by the fact that ~99% of
    voxels are healthy background. Its blind spot: where a patch has *no* ET,
    the overlap is 0 whatever the model draws, so the loss is 1 with zero
    slope. The model is never told that an invented ET was wrong.

    ``dice_ce``: Dice over the whole batch plus binary cross-entropy. The
    cross-entropy judges every voxel, so an invented region has a cost too.
    """

    def __init__(self, kind: str):
        super().__init__()
        if kind not in ("dice", "dice_ce"):
            raise ValueError(f"Unknown loss {kind!r}; use 'dice' or 'dice_ce'.")
        self.with_ce = kind == "dice_ce"
        self.dice = DiceLoss(sigmoid=True, squared_pred=True, smooth_nr=0.0, smooth_dr=1e-5, batch=self.with_ce)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if not self.with_ce:
            return self.dice(logits, target)
        # Full precision: averages over two million voxels do not fit half precision.
        with torch.autocast(device_type=logits.device.type, enabled=False):
            logits = logits.float()
            return self.dice(logits, target) + F.binary_cross_entropy_with_logits(logits, target)


def _seed_from(*parts: int) -> int:
    """One seed out of several numbers, e.g. (seed, epoch, step): the same numbers always give the same seed."""
    return int(np.random.SeedSequence(parts).generate_state(1, np.uint64)[0] >> np.uint64(1))


@torch.no_grad()
def update_ema(average: torch.nn.Module, model: torch.nn.Module, decay: float, step: int) -> None:
    """Move the averaged weights a little towards the current ones.

    Single training steps jump around; their running average is steadier. The
    average starts out short (early weights are useless) and grows to ``decay``.
    """
    decay = min(decay, (1 + step) / (10 + step))
    torch._foreach_lerp_(list(average.parameters()), list(model.parameters()), 1 - decay)


@contextlib.contextmanager
def _process_group() -> Iterator[tuple[int, int, torch.device]]:
    """(rank, number of processes, device). More than one process only when started with ``torchrun``."""
    world = int(os.environ.get("WORLD_SIZE", 1))
    if world == 1:
        yield 0, 1, pick_device()
        return
    local = int(os.environ["LOCAL_RANK"])
    gpu = torch.cuda.is_available()
    if gpu:
        torch.cuda.set_device(local)
    # A long timeout: the first process may still be preparing the cache.
    dist.init_process_group("nccl" if gpu else "gloo", timeout=timedelta(hours=1))
    try:
        yield dist.get_rank(), world, torch.device("cuda", local) if gpu else torch.device("cpu")
    finally:
        dist.destroy_process_group()


def _from_first(value, world: int):
    """The first process's value, in every process. They must all take the same decision."""
    if world == 1:
        return value
    box = [value]
    dist.broadcast_object_list(box, src=0)
    return box[0]


def _validate(model, volumes, count, config, device, rank=0, world=1) -> list[float]:
    """Mean Dice per region (TC, WT, ET) over all validation patients.

    ``volumes`` yields (index, image, true regions) for this process's share.
    """
    scores = torch.zeros(count, len(REGIONS), dtype=torch.float64, device=device)
    for index, image, truth in volumes:
        pred = predict_regions(model, image, tuple(config["roi_size"]), device, **inference_options(config))
        scores[index] = torch.tensor(dice_per_region(pred.numpy(), truth), dtype=torch.float64)
    if world > 1:
        dist.all_reduce(scores)         # every process filled in different rows; the others are 0
    return scores.mean(dim=0).tolist()


def _planned_epochs(history: dict, val_every: int, fit_hours: float, limit: int, at_least: int) -> int:
    """How many epochs fit into ``fit_hours`` at the measured speed (5% kept in reserve)."""
    done = len(history["train_loss"])
    val_seconds = history["val_seconds"][-1]
    # The first epoch is slower (files not in memory yet), so it is left out.
    train_seconds = float(np.median(history["train_seconds"][1:]))
    left = fit_hours * 3600 * 0.95 - sum(history["epoch_seconds"])
    total = done + int(left / (train_seconds + val_seconds / val_every))
    return max(at_least, min(limit, total))


class _FileData:
    """The v2 data path: read the NIfTI files every epoch, augment on the CPU with MONAI."""

    def __init__(self, train_cases, val_cases, roi_size, batch_size, num_workers, device):
        self.device = device
        self.train_loader = DataLoader(
            Dataset(train_cases, train_transforms(roi_size)),
            batch_size=batch_size, shuffle=True, num_workers=num_workers,
            pin_memory=device.type == "cuda",
        )
        self.val_loader = DataLoader(
            Dataset(val_cases, eval_transforms()), batch_size=1, shuffle=False, num_workers=num_workers
        )

    def train_batches(self, epoch: int) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        for batch in self.train_loader:
            yield (batch["image"].to(self.device, non_blocking=True),
                   batch["label"].to(self.device, non_blocking=True))

    def val_volumes(self) -> Iterator[tuple[int, torch.Tensor, np.ndarray]]:
        for index, batch in enumerate(self.val_loader):
            yield index, batch["image"][0], batch["label"][0].numpy() > 0.5


class _CachedData:
    """The v3 data path: patches from the prepared cache, augmented on the GPU, shared between processes.

    All randomness is derived from (seed, epoch, step, process), so an epoch
    looks the same whether or not training was interrupted before it.
    """

    def __init__(self, train_cases, val_cases, cache_dir, roi_size, batch_size, num_workers, device, rank, world,
                 seed, tumour_crop, strong_augment, modality_dropout):
        self.train_ids = [c["case_id"] for c in train_cases]
        self.val_ids = [c["case_id"] for c in val_cases]
        self.cache_dir, self.roi_size, self.batch_size, self.num_workers = cache_dir, roi_size, batch_size, num_workers
        self.device, self.rank, self.world, self.seed = device, rank, world, seed
        self.strong_augment, self.modality_dropout = strong_augment, modality_dropout
        self.patches = PatchDataset(self.train_ids, cache_dir, roi_size, tumour_crop, seed)

    def train_batches(self, epoch: int) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        self.patches.epoch = epoch
        order = np.random.default_rng([self.seed, epoch]).permutation(len(self.train_ids))
        share = len(order) // self.world           # every process must take the same number of steps
        if share == 0:
            raise ValueError("Fewer training patients than GPUs.")
        mine = order[self.rank :: self.world][:share].tolist()
        loader = torch.utils.data.DataLoader(
            self.patches, batch_size=self.batch_size, sampler=mine, num_workers=self.num_workers,
            pin_memory=self.device.type == "cuda", drop_last=share >= self.batch_size,
        )
        for step, batch in enumerate(loader):
            generator = torch.Generator(self.device).manual_seed(_seed_from(self.seed, epoch, step, self.rank))
            yield augment_batch(
                batch["image"].to(self.device, non_blocking=True), batch["label"].to(self.device, non_blocking=True),
                self.roi_size, generator, self.strong_augment, self.modality_dropout,
            )

    def val_volumes(self) -> Iterator[tuple[int, torch.Tensor, np.ndarray]]:
        for index in range(self.rank, len(self.val_ids), self.world):
            image, label = load_cached(self.val_ids[index], self.cache_dir)
            yield index, torch.from_numpy(np.array(image, dtype=np.float32)), brats_labels_to_regions(label) > 0


def train(
    data_dir: str | Path,
    out_dir: str | Path,
    epochs: int = 100,
    roi_size: tuple[int, int, int] = (128, 128, 128),
    batch_size: int = 1,
    lr: float = 1e-4,
    init_filters: int = 16,
    num_workers: int = 2,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 42,
    resume: bool = False,
    max_cases: int | None = None,
    max_hours: float | None = None,
    cache_dir: str | Path | None = None,
    loss: str = "dice",
    modality_dropout: float = 0.0,
    strong_augment: bool = False,
    tumour_crop: float = 0.0,
    ema_decay: float = 0.0,
    warmup_epochs: int = 0,
    val_every: int = 1,
    fit_hours: float | None = None,
    repeat: str | Path | None = None,
) -> dict:
    """Run training and return the history dict (also saved as history.json).

    Files written to ``out_dir``:
      split.json     which patient is in train / val / test (reused if present)
      best_model.pt  weights with the highest validation Dice
      last_model.pt  weights + optimizer state after the latest epoch (for --resume)
      history.json   loss and validation Dice per epoch

    With the defaults this is the v2 recipe. The other options need
    ``cache_dir`` (prepared patients, see ``cache.py``), except ``loss``,
    ``ema_decay``, ``warmup_epochs``, ``val_every`` and ``fit_hours``:

      loss              "dice" or "dice_ce" (see RegionLoss)
      modality_dropout  chance that a patient loses at least one sequence; above 0 the
                        checkpoint is marked ``supports_missing``
      strong_augment    rotation, zoom and scanner-like intensity changes
      tumour_crop       chance that a patch is aimed at the tumour
      ema_decay         validate and save a running average of the weights (0 = off)
      warmup_epochs     the learning rate climbs from near 0 during these epochs
      val_every         validate only every N epochs (and at the end)
      fit_hours         measure the speed in the first epochs, then choose the number of
                        epochs that fits into this many hours over all sessions together;
                        ``epochs`` is then only the upper limit
      repeat            JSON file {patient: times}: training patients shown more than once per
                        epoch, each time with another patch, e.g. because their kind is rare

    Started with ``torchrun``, several GPUs share the work; ``batch_size`` is per GPU.
    """
    if cache_dir is None and (modality_dropout or strong_augment or tumour_crop or repeat):
        raise ValueError("modality_dropout, strong_augment, tumour_crop and repeat need cache_dir.")
    if fit_hours is not None and (warmup_epochs <= PLAN_AFTER or epochs <= warmup_epochs):
        raise ValueError(f"fit_hours needs warmup_epochs above {PLAN_AFTER} (the learning rate must not depend on "
                         "the number of epochs before that is known) and epochs above warmup_epochs.")
    with _process_group() as (rank, world, device):
        if world > 1 and cache_dir is None:
            raise ValueError("Training on several GPUs needs cache_dir.")
        first = rank == 0           # only this process writes files and messages
        say = logger.info if first else logger.debug
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        roi_size = tuple(int(r) for r in roi_size)
        set_determinism(seed)

        # ---- data -------------------------------------------------------
        cases = find_cases(data_dir)
        if max_cases:
            cases = cases[:max_cases]

        split_path = out / "split.json"
        if first and not split_path.is_file():
            save_split(split_cases([c["case_id"] for c in cases], val_fraction, test_fraction, seed), split_path)
        elif first:
            say("Reusing existing split: %s", split_path)
        split = _from_first(load_split(split_path) if first else None, world)

        train_cases = select_cases(cases, split["train"])
        val_cases = select_cases(cases, split["val"])
        say("Patients: %d train / %d val / %d test (held out) | device: %s x %d",
            len(train_cases), len(val_cases), len(split["test"]), device.type, world)
        if cache_dir is None:
            data = _FileData(train_cases, val_cases, roi_size, batch_size, num_workers, device)
        else:
            if first:
                build_cache(train_cases + val_cases, cache_dir, workers=2 * num_workers)
            _from_first(None, world)        # the others wait here until the cache is complete
            if repeat is not None:
                times = json.loads(Path(repeat).read_text(encoding="utf-8"))
                train_cases = [c for c in train_cases for _ in range(int(times.get(c["case_id"], 1)))]
                say("Repeated patients: %d patches per epoch", len(train_cases))
            data = _CachedData(train_cases, val_cases, cache_dir, roi_size, batch_size, num_workers, device,
                               rank, world, seed, tumour_crop, strong_augment, modality_dropout)
            # Patches all have one size, so cuDNN may look for its fastest method once (set_determinism forbids it).
            # On a GPU this makes the last digits differ from run to run.
            torch.backends.cudnn.deterministic = False
            torch.backends.cudnn.benchmark = True

        # ---- model, loss, optimizer --------------------------------------
        model = build_model(init_filters).to(device)
        average = None
        if ema_decay > 0:
            average = build_model(init_filters).to(device).requires_grad_(False)
            average.load_state_dict(model.state_dict())
        loss_fn = RegionLoss(loss)
        if cache_dir is None:
            optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
        else:
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
        # Mixed precision: ~2x faster and about half the GPU memory. CUDA only.
        use_amp = device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        config = {
            "init_filters": init_filters,
            "roi_size": list(roi_size),
            "modalities": list(MODALITIES),
            "regions": list(REGIONS),
            "seed": seed,
            "supports_missing": modality_dropout > 0,
        }
        if cache_dir is not None:
            # The patches were cut from scans cropped to the brain, so predict that way too.
            config["inference"] = {"crop_to_brain": True, "blend": "gaussian"}
        config["recipe"] = {
            "loss": loss, "modality_dropout": modality_dropout, "strong_augment": strong_augment,
            "tumour_crop": tumour_crop, "ema_decay": ema_decay, "warmup_epochs": warmup_epochs, "lr": lr,
            "batch_size": batch_size, "processes": world, "cached": cache_dir is not None, "repeated": repeat is not None,
        }
        history = {"train_loss": [], "val_dice_mean": [], "val_dice": [], "val_epoch": [], "lr": [],
                   "epoch_seconds": [], "train_seconds": [], "val_seconds": []}
        start_epoch, best_dice, step = 0, -1.0, 0
        total = None if fit_hours is not None else epochs       # None: decided after PLAN_AFTER epochs

        last_path = out / "last_model.pt"
        if resume and last_path.is_file():
            ckpt = torch.load(last_path, map_location=device, weights_only=True)
            for key in ("init_filters", "roi_size"):
                if ckpt["config"][key] != config[key]:
                    raise ValueError(f"Cannot resume: {last_path} was trained with {key}={ckpt['config'][key]}, "
                                     f"not {config[key]}. Use another --out-dir to start a new model.")
            if ema_decay > 0 and "ema_state" not in ckpt:
                raise ValueError(f"Cannot resume: {last_path} was trained without ema_decay.")
            model.load_state_dict(ckpt["model_state"])
            if average is not None:
                average.load_state_dict(ckpt["ema_state"])
            optimizer.load_state_dict(ckpt["optimizer_state"])
            scaler.load_state_dict(ckpt["scaler_state"])
            history = {**{k: [] for k in history}, **ckpt["history"]}
            start_epoch, best_dice, step = ckpt["epoch"], ckpt["best_dice"], ckpt.get("step", 0)
            if fit_hours is not None:
                total = ckpt.get("total_epochs")
            say("Resumed from epoch %d (best val Dice %.4f)", start_epoch, best_dice)

        trained = model
        if world > 1:
            trained = torch.nn.parallel.DistributedDataParallel(
                model, device_ids=[device.index] if device.type == "cuda" else None)

        # ---- training loop -----------------------------------------------
        run_start = time.time()
        epoch = start_epoch
        while epoch < (total or epochs):
            t0 = time.time()
            if epoch < warmup_epochs:
                current_lr = lr * (epoch + 1) / (warmup_epochs + 1)
            else:
                # Cosine schedule: the learning rate decays smoothly from lr to ~0,
                # so the model takes big steps early and fine-tunes at the end.
                progress = (epoch - warmup_epochs) / max(1, (total or epochs) - warmup_epochs)
                current_lr = lr * 0.5 * (1.0 + math.cos(math.pi * progress))
            for group in optimizer.param_groups:
                group["lr"] = current_lr
            if cache_dir is not None:
                torch.manual_seed(_seed_from(seed, epoch, rank))      # for the dropout layers
            trained.train()
            running, steps, broken = 0.0, 0, 0
            for image, label in data.train_batches(epoch):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", enabled=use_amp):
                    loss_value = loss_fn(trained(image), label)
                scaler.scale(loss_value).backward()
                if cache_dir is not None:
                    # One odd patch must not throw the weights far away.
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 12.0)
                scaler.step(optimizer)
                scaler.update()
                step += 1
                steps += 1
                if average is not None:
                    update_ema(average, model, ema_decay, step)
                value = loss_value.item()
                if math.isfinite(value):
                    running += value
                else:
                    broken += 1
            # A rare half-precision overflow is skipped by the scaler. A run that has gone wrong must stop, not
            # use up the remaining GPU hours; last_model.pt still holds the epoch before.
            if broken > steps // 2:
                raise FloatingPointError(f"Epoch {epoch + 1}: the loss was not a number in {broken} of {steps} steps.")
            train_seconds = time.time() - t0

            finished = epoch + 1
            is_planning = total is None and finished == PLAN_AFTER
            validate = finished % val_every == 0 or finished == (total or epochs) or is_planning
            val_note = "no validation this epoch"
            if validate:
                t1 = time.time()
                val_dice = _validate(average or model, data.val_volumes(), len(val_cases), config, device, rank, world)
                val_mean = float(np.mean(val_dice))
                history["val_dice"].append(dict(zip(REGIONS, val_dice)))
                history["val_dice_mean"].append(val_mean)
                history["val_epoch"].append(finished)
                history["val_seconds"].append(round(time.time() - t1, 1))
                val_note = "val Dice TC %.3f WT %.3f ET %.3f | mean %.4f" % (*val_dice, val_mean)

            history["train_loss"].append(running / max(1, steps - broken))
            history["lr"].append(current_lr)
            history["train_seconds"].append(round(train_seconds, 1))
            history["epoch_seconds"].append(round(time.time() - t0, 1))
            history = _from_first(history, world)       # one clock, so every process plans and stops alike
            if is_planning:
                total = _planned_epochs(history, val_every, fit_hours, epochs, warmup_epochs + 1)
                say("Measured speed: %.0f s training + %.0f s validation. Planned: %d epochs in %.1f h.",
                    np.median(history["train_seconds"][1:]), history["val_seconds"][-1], total, fit_hours)

            improved = validate and val_mean > best_dice
            if improved:
                best_dice = val_mean
            if first:
                if improved:
                    save_checkpoint(out / "best_model.pt", average or model, config, epoch=finished, best_dice=best_dice)
                extra = {} if average is None else {"ema_state": average.state_dict()}
                save_checkpoint(
                    last_path, model, config, epoch=finished, best_dice=best_dice, history=history, step=step,
                    total_epochs=total, optimizer_state=optimizer.state_dict(), scaler_state=scaler.state_dict(),
                    **extra,
                )
                (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            say("epoch %3d/%s | loss %.4f | %s (best %.4f) | %.0fs", finished, total or "?",
                history["train_loss"][-1], val_note, best_dice, history["epoch_seconds"][-1])
            epoch += 1

            # Stop by ourselves if the next epoch would not fit in the time budget.
            # A session killed at its hard limit (e.g. on Kaggle) can lose its
            # output files; a clean stop keeps last_model.pt for --resume.
            if max_hours is not None and epoch < (total or epochs):
                next_epoch = history["train_seconds"][-1] + max(history["val_seconds"], default=0.0)
                stop = time.time() - run_start + next_epoch > max_hours * 3600
                if _from_first(stop, world):
                    say("Time budget of %.2f h reached after epoch %d. Run again with --resume to continue.",
                        max_hours, epoch)
                    break

        return history


def is_finished(out_dir: str | Path) -> bool:
    """True when ``last_model.pt`` has reached the last planned epoch."""
    path = Path(out_dir) / "last_model.pt"
    if not path.is_file():
        return False
    ckpt = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    total = ckpt.get("total_epochs")
    return total is not None and ckpt["epoch"] >= total


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 3D SegResNet on BraTS.")
    parser.add_argument("--data-dir", required=True, help="Folder containing the BraTS patient folders")
    parser.add_argument("--out-dir", default="runs/segresnet")
    parser.add_argument("--recipe", choices=sorted(RECIPES), default="v2",
                        help="A set of defaults for the options below (v3 needs --cache-dir)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--roi", type=int, nargs=3, default=[128, 128, 128], help="Training patch size")
    parser.add_argument("--batch-size", type=int, default=1, help="Patches per GPU and step")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--init-filters", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2, help="Loading processes per GPU")
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true", help="Continue from out-dir/last_model.pt")
    parser.add_argument("--max-cases", type=int, default=None, help="Use only the first N cases (quick trials)")
    parser.add_argument("--max-hours", type=float, default=None,
                        help="Stop cleanly before this many hours (set below the session limit, e.g. 8)")
    parser.add_argument("--cache-dir", default=None, help="Folder for prepared patients (about 10 GB for BraTS2020)")
    parser.add_argument("--loss", choices=["dice", "dice_ce"], default="dice")
    parser.add_argument("--modality-dropout", type=float, default=0.0,
                        help="Chance of hiding at least one sequence from a patient")
    parser.add_argument("--strong-augment", action="store_true")
    parser.add_argument("--tumour-crop", type=float, default=0.0, help="Chance that a patch is aimed at the tumour")
    parser.add_argument("--ema-decay", type=float, default=0.0)
    parser.add_argument("--warmup-epochs", type=int, default=0)
    parser.add_argument("--val-every", type=int, default=1)
    parser.add_argument("--fit-hours", type=float, default=None,
                        help="Choose the number of epochs that fits into this many hours, over all sessions")
    parser.add_argument("--repeat", default=None, help="JSON {patient: times}: patients shown several times per epoch")
    known, _ = parser.parse_known_args()
    parser.set_defaults(**RECIPES[known.recipe])
    options = vars(parser.parse_args())
    del options["recipe"]
    options["roi_size"] = tuple(options.pop("roi"))

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    train(**options)


if __name__ == "__main__":
    main()
