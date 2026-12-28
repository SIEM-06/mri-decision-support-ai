"""The v3 recipe: prepared cache, augmentation, hidden sequences, loss, averaged weights, resuming, two processes."""

import json
import os
import socket
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("monai")

from src.brats.augment import (  # noqa: E402
    augment_batch, centre_crop, drop_modalities, label_to_regions, modality_subsets, random_geometry, random_intensity,
)
from src.brats.cache import PatchDataset, build_cache, cache_case, is_cached, load_cached  # noqa: E402
from src.brats.data import brats_labels_to_regions, find_cases, load_split  # noqa: E402
from src.brats.model import build_model  # noqa: E402
from src.brats.train import (  # noqa: E402
    RECIPES, RegionLoss, _planned_epochs, is_finished, train, update_ema,
)
from src.brats.transforms import eval_transforms  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
V3 = {**RECIPES["v3"], "roi_size": (24, 24, 24), "init_filters": 8, "batch_size": 2, "num_workers": 0,
      "warmup_epochs": 1, "val_every": 2}


def _gen(seed=0):
    return torch.Generator().manual_seed(seed)


@pytest.fixture(scope="module")
def cache(fake_brats_dir, tmp_path_factory):
    folder = tmp_path_factory.mktemp("cache")
    build_cache(find_cases(fake_brats_dir), folder, workers=1)
    return folder


# ---- cache -------------------------------------------------------------------
def test_cache_holds_the_same_values_as_the_evaluation_transform(fake_brats_dir, cache):
    case = find_cases(fake_brats_dir)[0]
    full = eval_transforms()({"image": case["image"], "label": case["label"]})
    image, label = load_cached(case["case_id"], cache)
    inside = (full["image"] != 0).any(dim=0) | (full["label"] > 0.5).any(dim=0)
    where = torch.nonzero(inside)
    box = tuple(slice(int(a), int(b) + 1) for a, b in zip(where.amin(0), where.amax(0)))
    assert image.shape[1:] == label.shape == tuple(s.stop - s.start for s in box)
    assert np.allclose(image, full["image"][(slice(None), *box)], rtol=6e-4, atol=1e-6)   # float16: 11 bits
    assert np.array_equal(brats_labels_to_regions(label), full["label"][(slice(None), *box)])
    # nothing was cut off
    assert int((np.asarray(label) > 0).sum()) == int(full["label"][1].sum())


def test_cache_is_rebuilt_only_when_the_source_changes(fake_brats_dir, tmp_path):
    case = find_cases(fake_brats_dir)[0]
    cache_case(case, tmp_path)
    assert is_cached(case, tmp_path)
    stamp = (tmp_path / f"{case['case_id']}.image.npy").stat().st_mtime_ns
    cache_case(case, tmp_path)
    assert (tmp_path / f"{case['case_id']}.image.npy").stat().st_mtime_ns == stamp
    assert not is_cached({**case, "label": case["image"][0]}, tmp_path)
    assert not list(tmp_path.glob("*.tmp"))


def test_aimed_patches_contain_tumour_and_random_ones_repeat_exactly(tmp_path):
    # A patient much larger than the patch, with one enhancing voxel in a far corner of the brain.
    image = np.zeros((4, 60, 60, 60), np.float16)
    image[:, 2:58, 2:58, 2:58] = 1
    label = np.zeros((60, 60, 60), np.uint8)
    label[55, 4, 50] = 4
    np.save(tmp_path / "p.image.npy", image)
    np.save(tmp_path / "p.label.npy", label)
    np.savez(tmp_path / "p.points.npz", **{"1": np.zeros((0, 3), np.int16), "2": np.zeros((0, 3), np.int16),
                                           "4": np.array([[55, 4, 50]], np.int16)})
    aimed = PatchDataset(["p"], tmp_path, (16, 16, 16), tumour_crop=1.0, seed=1)
    blind = PatchDataset(["p"], tmp_path, (16, 16, 16), tumour_crop=0.0, seed=1)
    hits = {"aimed": 0, "blind": 0}
    for epoch in range(20):
        aimed.epoch = blind.epoch = epoch
        # The training patch is the middle of what is read; the tumour must be inside *that*.
        hits["aimed"] += bool((centre_crop(aimed[0]["label"], (16, 16, 16)) == 4).any())
        hits["blind"] += bool((centre_crop(blind[0]["label"], (16, 16, 16)) == 4).any())
        assert torch.equal(blind[0]["image"], blind[0]["image"])
    assert hits["aimed"] == 20 and hits["blind"] < 10


def test_a_scan_smaller_than_the_patch_is_padded_with_air(tmp_path):
    np.save(tmp_path / "s.image.npy", np.ones((4, 10, 12, 14), np.float16))
    np.save(tmp_path / "s.label.npy", np.full((10, 12, 14), 2, np.uint8))
    np.savez(tmp_path / "s.points.npz", **{"2": np.array([[5, 5, 5]], np.int16)})
    patch = PatchDataset(["s"], tmp_path, (16, 16, 16), 1.0, 0)[0]
    middle = centre_crop(patch["image"], (16, 16, 16))
    assert middle.shape == (4, 16, 16, 16) and int((middle[0] != 0).sum()) == 10 * 12 * 14
    assert int((patch["label"] == 2).sum()) == 10 * 12 * 14


# ---- hidden sequences -----------------------------------------------------------
def test_there_are_fifteen_combinations_and_none_is_empty():
    subsets = modality_subsets()
    assert len(subsets) == len(set(subsets)) == 15 and min(map(len, subsets)) == 1
    assert subsets[0] == ("flair", "t1", "t1ce", "t2")


def test_dropout_never_removes_every_channel_and_reaches_every_combination():
    image = torch.ones(3000, 4, 1, 1, 1)
    dropped = drop_modalities(image, 1.0, _gen())
    kept = (dropped[:, :, 0, 0, 0] != 0)
    assert kept.any(dim=1).all()                                  # at least one sequence always remains
    assert not kept.all(dim=1).any()                              # probability 1: something is always hidden
    counts = {}
    for row in kept.tolist():
        counts[tuple(row)] = counts.get(tuple(row), 0) + 1
    assert len(counts) == 14
    assert min(counts.values()) > 3000 / 14 * 0.6                  # a fair draw
    assert image.min() == 1                                         # the input is not changed


def test_dropout_respects_its_probability():
    image = torch.ones(4000, 4, 1, 1, 1)
    assert drop_modalities(image, 0.0, _gen()) is image
    share = (drop_modalities(image, 0.5, _gen())[:, :, 0, 0, 0] == 0).any(dim=1).float().mean()
    assert 0.46 < share < 0.54


# ---- augmentation ------------------------------------------------------------------
def test_labels_become_the_same_regions_as_everywhere_else():
    label = torch.randint(0, 5, (2, 6, 6, 6))
    for one, regions in zip(label, label_to_regions(label)):
        assert np.array_equal(regions.numpy(), brats_labels_to_regions(one.numpy()))


def test_without_strong_augmentation_only_mirroring_is_applied():
    label = torch.zeros(1, 20, 20, 20, dtype=torch.uint8)
    image = torch.randn(1, 4, 20, 20, 20)
    out, _ = augment_batch(image, label, (16, 16, 16), _gen(3), strong=False, modality_dropout=0.0)
    middle = centre_crop(image, (16, 16, 16))
    candidates = [torch.flip(middle, [d for d, use in zip((2, 3, 4), (a, b, c)) if use] or [0])
                  for a in (0, 1) for b in (0, 1) for c in (0, 1)]
    assert any(torch.equal(out, c) for c in candidates)


def test_geometry_moves_image_and_masks_together_and_keeps_them_nested():
    # The image *is* the label drawing, so after any motion the masks must match a threshold of the image.
    grid = torch.stack(torch.meshgrid(*[torch.arange(40.0)] * 3, indexing="ij"))
    distance = ((grid - torch.tensor([24.0, 18.0, 20.0]).view(3, 1, 1, 1)) ** 2).sum(0).sqrt()
    label = torch.zeros(40, 40, 40, dtype=torch.uint8)
    label[distance < 12], label[distance < 8], label[distance < 4] = 2, 1, 4
    image = torch.ones(1, 4, 40, 40, 40)
    image[0, 1] += (distance < 12).float()
    image[0, 2] += (distance < 4).float()
    regions = label_to_regions(label[None])
    for seed in range(6):
        x, y = random_geometry(image, regions, (32, 32, 32), _gen(seed), probability=1.0)
        assert x.shape == (1, 4, 32, 32, 32) and y.shape == (1, 3, 32, 32, 32)
        assert set(y.unique().tolist()) <= {0.0, 1.0}
        assert bool((y[0, 2] <= y[0, 0]).all() and (y[0, 0] <= y[0, 1]).all())
        full = x[0, 0] > 0.999          # not touched by the rim of the volume
        assert torch.equal((x[0, 1] > 1.5) & full, (y[0, 1] > 0.5) & full)
        assert torch.equal((x[0, 2] > 1.5) & full, (y[0, 2] > 0.5) & full)
        assert 0.5 < float(y[0, 1].sum() / regions[0, 1].sum()) < 1.9       # zoom between 0.85 and 1.2 per axis


def test_a_pure_shift_free_geometry_equals_the_centre_crop():
    image = torch.randn(1, 4, 21, 20, 23)
    regions = (torch.rand(1, 3, 21, 20, 23) > 0.5).float()
    # Zero rotation and zoom 1, through the interpolation path; flips are undone by trying them all.
    x, y = random_geometry(image, regions, (16, 15, 16), _gen(1), probability=1.0, max_degrees=0.0, zoom=(1.0, 1.0))
    middle, mask = centre_crop(image, (16, 15, 16)), centre_crop(regions, (16, 15, 16))
    flips = [[d for d, use in zip((2, 3, 4), (a, b, c)) if use] for a in (0, 1) for b in (0, 1) for c in (0, 1)]
    assert any(torch.allclose(x, torch.flip(middle, f), atol=1e-4) and torch.equal(y, torch.flip(mask, f)) for f in flips)


def test_intensity_changes_keep_the_air_at_zero_and_are_repeatable():
    image = torch.randn(4, 4, 20, 20, 20)
    image[:, :, :6] = 0
    image[1, 2] = 0                     # a missing sequence stays missing
    before = image.clone()
    out = random_intensity(image, _gen(5))
    assert torch.equal(image, before)
    assert torch.isfinite(out).all() and (out[:, :, :6] == 0).all() and (out[1, 2] == 0).all()
    assert not torch.equal(out, image)
    assert torch.equal(out, random_intensity(image, _gen(5)))


# ---- loss ------------------------------------------------------------------------------
def test_only_the_new_loss_punishes_an_invented_region():
    """The reason for the change: with the old loss a patch without ET gives the ET output no slope at all."""
    target = torch.zeros(1, 3, 8, 8, 8)
    target[:, :2, 2:6, 2:6, 2:6] = 1                  # tumour core and whole tumour, no enhancing part
    slopes = {}
    for kind in ("dice", "dice_ce"):
        logits = torch.full((1, 3, 8, 8, 8), 2.0, requires_grad=True)     # the model claims ET everywhere
        RegionLoss(kind)(logits, target).backward()
        slopes[kind] = logits.grad[0, 2]
    assert slopes["dice"].abs().max() == 0
    assert (slopes["dice_ce"] > 0).all()              # positive slope: the step lowers the wrong claim


def test_loss_is_small_for_a_perfect_answer_and_rejects_unknown_names():
    target = (torch.rand(2, 3, 8, 8, 8) > 0.5).float()
    assert RegionLoss("dice_ce")((target - 0.5) * 40, target) < 1e-3
    with pytest.raises(ValueError):
        RegionLoss("focal")


def test_average_weights_follow_the_model():
    model, average = torch.nn.Linear(1, 1, bias=False), torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1.0)
        average.weight.fill_(0.0)
    update_ema(average, model, 0.9, step=10_000)
    assert average.weight.item() == pytest.approx(0.1)
    update_ema(average, model, 0.9, step=0)            # early on the average is short
    assert average.weight.item() == pytest.approx(0.1 + 0.9 * 0.9)


# ---- training runs ------------------------------------------------------------------------
def _states(folder):
    last = torch.load(folder / "last_model.pt", weights_only=True)
    return last["model_state"], last["ema_state"], last["history"]


def test_a_resumed_run_is_identical_to_an_uninterrupted_one(fake_brats_dir, cache, tmp_path):
    options = {**V3, "epochs": 4, "cache_dir": cache}
    train(fake_brats_dir, tmp_path / "whole", **options)
    # Stopped after every epoch by the time budget, as a Kaggle session would be.
    for _ in range(4):
        train(fake_brats_dir, tmp_path / "parts", max_hours=1e-9, resume=True, **options)
    whole, parts = _states(tmp_path / "whole"), _states(tmp_path / "parts")
    for a, b in zip(whole[:2], parts[:2]):
        assert all(torch.equal(a[k], b[k]) for k in a)
    for key in ("train_loss", "val_dice", "val_epoch", "lr"):
        assert whole[2][key] == parts[2][key]
    assert whole[2]["val_epoch"] == [2, 4]
    assert is_finished(tmp_path / "whole") and is_finished(tmp_path / "parts")
    assert not is_finished(tmp_path / "nothing_here")


def test_v3_checkpoint_says_what_it_can_do_and_holds_the_averaged_weights(fake_brats_dir, cache, tmp_path):
    train(fake_brats_dir, tmp_path, cache_dir=cache, **{**V3, "epochs": 2})
    best = torch.load(tmp_path / "best_model.pt", weights_only=True)
    last = torch.load(tmp_path / "last_model.pt", weights_only=True)
    assert best["config"]["supports_missing"] is True
    assert best["config"]["inference"] == {"crop_to_brain": True, "blend": "gaussian"}
    assert best["config"]["recipe"]["modality_dropout"] == 0.5
    assert all(torch.equal(best["model_state"][k], last["ema_state"][k]) for k in best["model_state"])
    assert any(not torch.equal(last["model_state"][k], last["ema_state"][k]) for k in last["model_state"])


def test_v3_training_learns_something(fake_brats_dir, cache, tmp_path):
    history = train(fake_brats_dir, tmp_path, cache_dir=cache, **{**V3, "epochs": 12, "lr": 3e-3, "val_every": 12})
    assert np.mean(history["train_loss"][-3:]) < np.mean(history["train_loss"][:3])


def test_old_recipe_is_still_the_default_and_refuses_missing_sequences(tiny_checkpoint):
    config = torch.load(tiny_checkpoint, weights_only=True)["config"]
    assert config["supports_missing"] is False and "inference" not in config
    assert config["recipe"]["loss"] == "dice" and config["recipe"]["ema_decay"] == 0.0


def test_new_options_without_a_cache_are_refused(fake_brats_dir, tmp_path):
    with pytest.raises(ValueError, match="cache_dir"):
        train(fake_brats_dir, tmp_path, modality_dropout=0.5)


def test_resuming_with_another_network_size_is_refused(fake_brats_dir, cache, tmp_path):
    train(fake_brats_dir, tmp_path, cache_dir=cache, **{**V3, "epochs": 1})
    with pytest.raises(ValueError, match="init_filters"):
        train(fake_brats_dir, tmp_path, cache_dir=cache, resume=True, **{**V3, "epochs": 2, "init_filters": 16})


def test_number_of_epochs_is_planned_from_the_measured_speed():
    # 100 s per epoch, validation of 50 s every 5 epochs = 110 s per epoch on average.
    history = {"train_loss": [1, 1, 1], "train_seconds": [500, 100, 100], "val_seconds": [50],
               "epoch_seconds": [500, 100, 150]}
    left = 10 * 3600 * 0.95 - 750
    assert _planned_epochs(history, 5, 10, limit=1000, at_least=6) == 3 + int(left / 110)
    assert _planned_epochs(history, 5, 10, limit=200, at_least=6) == 200
    assert _planned_epochs(history, 5, 0.1, limit=200, at_least=6) == 6


def test_planned_run_keeps_its_plan_after_resuming(fake_brats_dir, cache, tmp_path):
    options = {**V3, "epochs": 8, "warmup_epochs": 4, "fit_hours": 5, "cache_dir": cache}
    train(fake_brats_dir, tmp_path, max_hours=1e-9, **options)
    assert torch.load(tmp_path / "last_model.pt", weights_only=True)["total_epochs"] is None
    assert not is_finished(tmp_path)
    history = train(fake_brats_dir, tmp_path, resume=True, **options)
    assert torch.load(tmp_path / "last_model.pt", weights_only=True)["total_epochs"] == 8     # the upper limit
    assert len(history["train_loss"]) == 8 and history["val_epoch"][0] == 2 and 3 in history["val_epoch"]
    assert history["lr"][:4] == pytest.approx([2e-4 * i / 5 for i in (1, 2, 3, 4)])


def _with_torchrun(arguments: list[str], env: dict) -> list[subprocess.CompletedProcess]:
    """As on Kaggle."""
    return [subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node", "2",
                            *arguments], cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)]


def _by_hand(arguments: list[str], env: dict) -> list[subprocess.CompletedProcess]:
    """The same two processes without torchrun, which cannot start on Windows: PyTorch is built without libuv there
    and torchrun's own meeting point ignores USE_LIBUV=0. The training code itself does respect it."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    env = env | {"USE_LIBUV": "0", "WORLD_SIZE": "2", "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port)}
    with ThreadPoolExecutor(2) as pool:         # both must run at once and have their output read
        return list(pool.map(lambda rank: subprocess.run(
            [sys.executable, *arguments], cwd=ROOT, env=env | {"RANK": rank, "LOCAL_RANK": rank},
            capture_output=True, text=True, timeout=300), ("0", "1")))


@pytest.mark.parametrize("start", [
    pytest.param(_with_torchrun, marks=pytest.mark.skipif(os.name == "nt", reason="no libuv in PyTorch for Windows")),
    _by_hand,
])
def test_two_processes_train_one_model(start, fake_brats_dir, cache, tmp_path):
    """The two-GPU path, on two CPU processes: same steps, one set of files, same validation as one process."""
    env = {**os.environ, "OMP_NUM_THREADS": "1", "PYTHONPATH": str(ROOT)}
    arguments = ["-m", "src.brats.train", "--recipe", "v3", "--data-dir", str(fake_brats_dir), "--cache-dir", str(cache),
                 "--out-dir", str(tmp_path), "--roi", "16", "16", "16", "--init-filters", "8", "--batch-size", "1",
                 "--num-workers", "0", "--warmup-epochs", "1", "--val-every", "1"]
    for epochs in ("1", "2"):
        done = start([*arguments, "--epochs", epochs, "--resume"], env)
        output = "\n".join(d.stderr for d in done)
        assert all(d.returncode == 0 for d in done), output[-3000:]
    history = json.loads((tmp_path / "history.json").read_text())
    assert len(history["train_loss"]) == 2 and "Resumed from epoch 1" in output
    ckpt = torch.load(tmp_path / "last_model.pt", weights_only=True)
    assert ckpt["config"]["recipe"]["processes"] == 2
    n_train = len(load_split(tmp_path / "split.json")["train"])
    assert ckpt["step"] == 2 * (n_train // 2)               # each patient once per epoch, two at a time

    # The validation shared between two processes equals the one computed by a single process.
    from src.brats.data import select_cases
    from src.brats.train import _CachedData, _validate

    val = select_cases(find_cases(fake_brats_dir), load_split(tmp_path / "split.json")["val"])
    model = build_model(8)
    model.load_state_dict(ckpt["ema_state"])
    data = _CachedData(val, val, cache, (16, 16, 16), 1, 0, torch.device("cpu"), 0, 1, 42, 0.0, False, 0.0)
    alone = _validate(model, data.val_volumes(), len(val), ckpt["config"], torch.device("cpu"))
    assert alone == pytest.approx([history["val_dice"][-1][r] for r in ("TC", "WT", "ET")], abs=1e-3)


# ---- repeated patients ---------------------------------------------------------
def test_repeated_patients_are_seen_more_often_with_other_patches(fake_brats_dir, cache, tmp_path, caplog):
    from src.brats.data import save_split

    ids = [c["case_id"] for c in find_cases(fake_brats_dir)]
    save_split({"train": ids[:3], "val": ids[3:4], "test": []}, tmp_path / "split.json")
    (tmp_path / "repeat.json").write_text(json.dumps({ids[0]: 3, "not here": 5}))
    with caplog.at_level("INFO"):
        train(fake_brats_dir, tmp_path, cache_dir=cache, repeat=tmp_path / "repeat.json", **{**V3, "epochs": 1})
    assert "Repeated patients: 5 patches per epoch" in caplog.text
    assert torch.load(tmp_path / "last_model.pt", weights_only=True)["config"]["recipe"]["repeated"] is True
    patches = PatchDataset([ids[0]] * 3, cache, (16, 16, 16), 0.0, seed=0)
    assert not torch.equal(patches[0]["image"], patches[1]["image"])
    with pytest.raises(ValueError, match="need cache_dir"):
        train(fake_brats_dir, tmp_path, repeat=tmp_path / "repeat.json")
