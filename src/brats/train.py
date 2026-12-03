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
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from pathlib import Path

import numpy as np
import torch
from monai.data import DataLoader, Dataset
from monai.losses import DiceLoss
from monai.utils import set_determinism

from src.brats.data import MODALITIES, REGIONS, find_cases, load_split, save_split, select_cases, split_cases
from src.brats.metrics import dice_per_region
from src.brats.model import build_model, pick_device, predict_regions, save_checkpoint
from src.brats.transforms import eval_transforms, train_transforms

logger = logging.getLogger(__name__)


def _validate(model, loader, roi_size, device) -> list[float]:
    """Mean Dice per region (TC, WT, ET) over all validation patients."""
    scores = []
    for batch in loader:
        pred = predict_regions(model, batch["image"][0], roi_size, device)
        scores.append(dice_per_region(pred.numpy(), batch["label"][0].numpy() > 0.5))
    return np.mean(scores, axis=0).tolist()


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
) -> dict:
    """Run training and return the history dict (also saved as history.json).

    Files written to ``out_dir``:
      split.json     which patient is in train / val / test (reused if present)
      best_model.pt  weights with the highest validation Dice
      last_model.pt  weights + optimizer state after the latest epoch (for --resume)
      history.json   loss and validation Dice per epoch
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    roi_size = tuple(int(r) for r in roi_size)
    set_determinism(seed)
    device = pick_device()

    # ---- data -----------------------------------------------------------
    cases = find_cases(data_dir)
    if max_cases:
        cases = cases[:max_cases]

    split_path = out / "split.json"
    if split_path.is_file():
        split = load_split(split_path)
        logger.info("Reusing existing split: %s", split_path)
    else:
        split = split_cases([c["case_id"] for c in cases], val_fraction, test_fraction, seed)
        save_split(split, split_path)

    train_cases = select_cases(cases, split["train"])
    val_cases = select_cases(cases, split["val"])
    logger.info(
        "Patients: %d train / %d val / %d test (held out) | device: %s",
        len(train_cases), len(val_cases), len(split["test"]), device,
    )

    train_loader = DataLoader(
        Dataset(train_cases, train_transforms(roi_size)),
        batch_size=batch_size, shuffle=True, num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        Dataset(val_cases, eval_transforms()), batch_size=1, shuffle=False, num_workers=num_workers
    )

    # ---- model, loss, optimizer ----------------------------------------
    model = build_model(init_filters).to(device)
    # Dice loss = 1 - Dice. Unlike plain per-voxel accuracy it is not fooled by
    # the fact that ~99% of voxels are healthy background.
    loss_fn = DiceLoss(sigmoid=True, squared_pred=True, smooth_nr=0.0, smooth_dr=1e-5)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    # Mixed precision: ~2x faster and about half the GPU memory. CUDA only.
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    config = {
        "init_filters": init_filters,
        "roi_size": list(roi_size),
        "modalities": list(MODALITIES),
        "regions": list(REGIONS),
        "seed": seed,
    }
    history = {"train_loss": [], "val_dice_mean": [], "val_dice": [], "lr": [], "epoch_seconds": []}
    start_epoch, best_dice = 0, -1.0

    last_path = out / "last_model.pt"
    if resume and last_path.is_file():
        ckpt = torch.load(last_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scaler.load_state_dict(ckpt["scaler_state"])
        history, start_epoch, best_dice = ckpt["history"], ckpt["epoch"], ckpt["best_dice"]
        logger.info("Resumed from epoch %d (best val Dice %.4f)", start_epoch, best_dice)

    # ---- training loop --------------------------------------------------
    run_start = time.time()
    for epoch in range(start_epoch, epochs):
        t0 = time.time()
        # Cosine schedule: the learning rate decays smoothly from lr to ~0,
        # so the model takes big steps early and fine-tunes at the end.
        current_lr = lr * 0.5 * (1.0 + math.cos(math.pi * epoch / epochs))
        for group in optimizer.param_groups:
            group["lr"] = current_lr
        model.train()
        running = 0.0
        for batch in train_loader:
            image = batch["image"].to(device, non_blocking=True)
            label = batch["label"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                loss = loss_fn(model(image), label)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += loss.item()

        val_dice = _validate(model, val_loader, roi_size, device)
        val_mean = float(np.mean(val_dice))

        history["train_loss"].append(running / max(1, len(train_loader)))
        history["val_dice"].append(dict(zip(REGIONS, val_dice)))
        history["val_dice_mean"].append(val_mean)
        history["lr"].append(current_lr)
        history["epoch_seconds"].append(round(time.time() - t0, 1))

        if val_mean > best_dice:
            best_dice = val_mean
            save_checkpoint(out / "best_model.pt", model, config, epoch=epoch + 1, best_dice=best_dice)
        save_checkpoint(
            last_path, model, config, epoch=epoch + 1, best_dice=best_dice, history=history,
            optimizer_state=optimizer.state_dict(), scaler_state=scaler.state_dict(),
        )
        (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

        logger.info(
            "epoch %3d/%d | loss %.4f | val Dice TC %.3f WT %.3f ET %.3f | mean %.4f (best %.4f) | %.0fs",
            epoch + 1, epochs, history["train_loss"][-1], *val_dice, val_mean, best_dice,
            history["epoch_seconds"][-1],
        )

        # Stop by ourselves if the next epoch would not fit in the time budget.
        # A session killed at its hard limit (e.g. on Kaggle) can lose its
        # output files; a clean stop keeps last_model.pt for --resume.
        if max_hours is not None and epoch + 1 < epochs:
            elapsed = time.time() - run_start
            if elapsed + history["epoch_seconds"][-1] > max_hours * 3600:
                logger.info(
                    "Time budget of %.2f h reached after epoch %d. Run again with --resume to continue.",
                    max_hours, epoch + 1,
                )
                break

    return history


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 3D SegResNet on BraTS.")
    parser.add_argument("--data-dir", required=True, help="Folder containing the BraTS patient folders")
    parser.add_argument("--out-dir", default="runs/segresnet")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--roi", type=int, nargs=3, default=[128, 128, 128], help="Training patch size")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--init-filters", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true", help="Continue from out-dir/last_model.pt")
    parser.add_argument("--max-cases", type=int, default=None, help="Use only the first N cases (quick trials)")
    parser.add_argument("--max-hours", type=float, default=None,
                        help="Stop cleanly before this many hours (set below the session limit, e.g. 8)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    train(
        args.data_dir, args.out_dir, epochs=args.epochs, roi_size=tuple(args.roi),
        batch_size=args.batch_size, lr=args.lr, init_filters=args.init_filters,
        num_workers=args.num_workers, val_fraction=args.val_fraction,
        test_fraction=args.test_fraction, seed=args.seed, resume=args.resume,
        max_cases=args.max_cases, max_hours=args.max_hours,
    )


if __name__ == "__main__":
    main()
