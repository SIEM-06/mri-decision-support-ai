"""Missing sequences at prediction time, the 15-combination table, clean-up limits, and old-against-new comparison."""

import csv
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("monai")
nib = pytest.importorskip("nibabel")

from src.brats.data import MODALITIES, REGIONS, find_cases, save_split  # noqa: E402
from src.brats.evaluate import evaluate, missing_table  # noqa: E402
from src.brats.missing_table import keep_modalities  # noqa: E402
from src.brats.model import (  # noqa: E402
    brain_box, build_model, inference_options, load_checkpoint, predict_probabilities, save_checkpoint,
)
from src.brats.paired import bootstrap_mean, format_table, paired_comparison  # noqa: E402
from src.brats.postprocess import postprocess_limits, postprocess_regions  # noqa: E402
from src.brats.predict import load_case, predict_case  # noqa: E402
from src.brats.stability import stability_map  # noqa: E402
from src.brats.transforms import InputError, eval_transforms  # noqa: E402
from src.brats.tune import choose_limit, tune  # noqa: E402


@pytest.fixture(scope="module")
def flexible(tiny_checkpoint, tmp_path_factory):
    """The tiny model, declared to support missing sequences and to run cropped like a v3 model."""
    model, ckpt = load_checkpoint(tiny_checkpoint)
    path = tmp_path_factory.mktemp("flexible") / "best_model.pt"
    save_checkpoint(path, model, {**ckpt["config"], "supports_missing": True,
                                  "inference": {"crop_to_brain": True, "blend": "gaussian"}}, epoch=1)
    return path


@pytest.fixture(scope="module")
def split_file(fake_brats_dir, tmp_path_factory):
    ids = [c["case_id"] for c in find_cases(fake_brats_dir)]
    path = tmp_path_factory.mktemp("split") / "split.json"
    save_split({"train": ids[:4], "val": ids[4:6], "test": ids[6:]}, path)
    return path


# ---- predict -----------------------------------------------------------------------------
def test_old_model_refuses_missing_sequences_in_turkish(tiny_checkpoint, fake_brats_dir, tmp_path):
    flair, t1, _, t2 = find_cases(fake_brats_dir)[0]["image"]
    for paths in ([flair, t1, None, t2], {"flair": flair, "t1": t1, "t2": t2}):
        with pytest.raises(InputError, match="dört sekansın dördünü.*eksik: T1ce"):
            predict_case(tiny_checkpoint, paths, tmp_path / "seg.nii.gz")
    with pytest.raises(InputError, match="T1ce"):
        stability_map(tiny_checkpoint, [flair, t1, None, t2], tmp_path / "seg.nii.gz")
    assert not (tmp_path / "seg.nii.gz").exists()


def test_flexible_model_accepts_a_subset_as_list_or_dict(flexible, fake_brats_dir, tmp_path):
    paths = dict(zip(MODALITIES, find_cases(fake_brats_dir)[0]["image"]))
    a = predict_case(flexible, {"t1ce": paths["t1ce"], "t2": paths["t2"]}, tmp_path / "a.nii.gz")
    b = predict_case(flexible, [None, None, paths["t1ce"], paths["t2"]], tmp_path / "b.nii.gz")
    assert a["modalities"] == b["modalities"] == ["t1ce", "t2"] and a["volumes_cm3"] == b["volumes_cm3"]
    saved, scan = nib.load(tmp_path / "a.nii.gz"), nib.load(paths["t1ce"])
    assert saved.shape == scan.shape and np.allclose(saved.affine, scan.affine)
    stability = stability_map(flexible, {"t2": paths["t2"]}, tmp_path / "s.nii.gz")
    assert stability["status"] == "done"


def test_a_missing_sequence_is_a_channel_of_zeros_and_the_rest_is_unchanged(fake_brats_dir):
    paths = find_cases(fake_brats_dir)[0]["image"]
    whole, part = load_case(paths), load_case([paths[0], None, None, paths[3]])
    assert torch.equal(part[0], whole[0]) and torch.equal(part[3], whole[3])
    assert not part[1].any() and not part[2].any()
    assert torch.equal(part, keep_modalities(whole, ("flair", "t2")))      # evaluation simulates exactly this


def test_no_sequence_at_all_and_unknown_names_are_refused(flexible, fake_brats_dir, tmp_path):
    with pytest.raises(InputError, match="En az bir sekans"):
        predict_case(flexible, [None] * 4, tmp_path / "x.nii.gz")
    with pytest.raises(ValueError, match="Unknown modality adc"):
        predict_case(flexible, {"adc": "x.nii"}, tmp_path / "x.nii.gz")


# ---- cropped inference ----------------------------------------------------------------------
def test_cropping_gives_the_same_answer_inside_and_zero_outside():
    class Pointwise(torch.nn.Module):
        def forward(self, x):
            return x[:, :3] * 2 + 1

    image = torch.zeros(4, 30, 28, 26)
    image[:, 5:20, 8:25, 3:23] = torch.randn(4, 15, 17, 20)
    assert brain_box(image) == (slice(5, 20), slice(8, 25), slice(3, 23))
    plain = predict_probabilities(Pointwise(), image, (16, 16, 16), "cpu", tta=True)
    cropped = predict_probabilities(Pointwise(), image, (16, 16, 16), "cpu", tta=True, crop=True, blend="gaussian")
    box = (slice(None), *brain_box(image))
    assert torch.allclose(cropped[box], plain[box], atol=1e-5)
    outside = torch.ones(3, 30, 28, 26, dtype=torch.bool)
    outside[box] = False
    assert cropped[outside].max() == 0
    empty = torch.zeros(4, 8, 8, 8)
    assert predict_probabilities(Pointwise(), empty, (8, 8, 8), "cpu", crop=True).shape == (3, 8, 8, 8)


def test_old_checkpoints_keep_running_exactly_as_before(tiny_checkpoint):
    _, ckpt = load_checkpoint(tiny_checkpoint)
    assert inference_options(ckpt["config"]) == {"crop": False, "blend": "constant"}
    assert postprocess_limits(ckpt["config"]) == {"min_component_voxels": 0, "et_min_voxels": 0}


# ---- evaluate ------------------------------------------------------------------------------
def test_missing_table_has_fifteen_rows_per_patient_and_resumes(flexible, fake_brats_dir, split_file, tmp_path):
    first = missing_table(fake_brats_dir, flexible, split_file, tmp_path)
    table = tmp_path / "test_missing_per_case.csv"
    rows = list(csv.DictReader(open(table, newline="")))
    assert len(rows) == 2 * 15 and len({r["modalities"] for r in rows}) == 15
    assert first["num_cases"] == 2 and len(first["combinations"]) == 15
    assert json.loads((tmp_path / "test_missing_table.json").read_text()) == first

    # The full combination equals the normal evaluation; a subset equals --modalities.
    for kept in (MODALITIES, ("flair", "t1ce")):
        summary = evaluate(fake_brats_dir, flexible, split_file, tmp_path / "x", num_workers=0, modalities=kept)
        for region in REGIONS:
            assert first["combinations"]["+".join(kept)][region]["mean"] == pytest.approx(summary["dice"][region]["mean"])
        assert summary["modalities"] == list(kept)

    # Killed in the middle of the second patient, then started again.
    lines = table.read_text().splitlines(keepends=True)
    table.write_text("".join(lines[: 1 + 15 + 4]) + lines[20][:25])
    assert missing_table(fake_brats_dir, flexible, split_file, tmp_path) == first
    assert len(list(csv.DictReader(open(table, newline="")))) == 30


def test_missing_table_refuses_an_old_model_and_foreign_results(flexible, tiny_checkpoint, fake_brats_dir, split_file, tmp_path):
    with pytest.raises(InputError, match="dört sekansın"):
        missing_table(fake_brats_dir, tiny_checkpoint, split_file, tmp_path)
    missing_table(fake_brats_dir, flexible, split_file, tmp_path)
    model, ckpt = load_checkpoint(flexible)
    save_checkpoint(tmp_path / "other.pt", model, {**ckpt["config"], "seed": 7})
    with pytest.raises(ValueError, match="another model"):
        missing_table(fake_brats_dir, tmp_path / "other.pt", split_file, tmp_path)


def test_evaluate_reports_groups_and_the_exact_weights(tiny_checkpoint, fake_brats_dir, split_file, tmp_path):
    ids = [c["case_id"] for c in find_cases(fake_brats_dir)]
    mapping = fake_brats_dir / "name_mapping.csv"
    mapping.write_text("Grade,BraTS_2020_subject_ID\n" + "".join(f"{'LGG' if i == ids[-1] else 'HGG'},{i}\n" for i in ids))
    try:
        summary = evaluate(fake_brats_dir, tiny_checkpoint, split_file, tmp_path, num_workers=0)
    finally:
        mapping.unlink()
    rows = {r["case_id"]: r for r in csv.DictReader(open(tmp_path / "test_per_case.csv", newline=""))}
    assert summary["groups"]["LGG"]["num_cases"] == 1
    assert summary["groups"]["LGG"]["WT"]["mean"] == pytest.approx(float(rows[ids[-1]]["dice_WT"]))
    sizes = [float(r["true_cm3_ET"]) for r in rows.values()]
    assert summary["groups"].get("et_below_1cm3", {"num_cases": 0})["num_cases"] == sum(0 < s < 1 for s in sizes)
    import hashlib
    assert summary["checkpoint_sha256"] == hashlib.sha256(tiny_checkpoint.read_bytes()).hexdigest()


# ---- clean-up limits ---------------------------------------------------------------------------
def test_a_tiny_enhancing_region_becomes_core_below_the_limit():
    regions = np.zeros((3, 10, 10, 10), bool)
    regions[1, 2:8, 2:8, 2:8] = regions[0, 3:7, 3:7, 3:7] = regions[2, 4:6, 4:6, 4:6] = True     # ET: 8 voxels
    kept, dropped = postprocess_regions(regions, 0, 8), postprocess_regions(regions, 0, 9)
    assert kept[2].sum() == 8 and dropped[2].sum() == 0
    assert np.array_equal(dropped[:2], regions[:2])


def test_limit_must_help_clearly_and_hide_nobodys_region():
    flat = np.array([0.5, 0.5])
    assert choose_limit({0: flat, 50: flat + 0.1, 100: flat + 0.2}, {0: 0, 50: 0, 100: 0}) == 100
    assert choose_limit({0: flat, 50: flat + 0.1, 100: flat + 0.2}, {0: 0, 50: 0, 100: 1}) == 50     # 100 hides one
    assert choose_limit({0: flat, 50: flat + 0.004}, {0: 0, 50: 0}) == 0                               # too small a gain
    assert choose_limit({0: flat, 50: flat + 0.1, 100: flat + 0.1}, {0: 0, 50: 0, 100: 0}) == 50       # tie: smaller


def test_tuning_reads_only_validation_patients_and_is_used_afterwards(flexible, fake_brats_dir, split_file, tmp_path, monkeypatch):
    import src.brats.tune as module

    path = tmp_path / "best_model.pt"
    path.write_bytes(flexible.read_bytes())
    seen = []
    real = eval_transforms()
    monkeypatch.setattr(module, "eval_transforms", lambda: lambda d: seen.append(d["label"]) or real(d))
    # Pretend that a limit of 100 000 voxels, more than any fake ET, was the clear winner.
    monkeypatch.setattr(module, "ET_CANDIDATES", (0, 100_000))
    monkeypatch.setattr(module, "choose_limit", lambda scores, lost: max(scores) if 100_000 in scores else 0)
    report = tune(fake_brats_dir, path, split_file, tmp_path / "report.json")
    val = json.loads(split_file.read_text())["val"]
    assert len(seen) == len(val) and all(any(i in p for i in val) for p in seen)
    assert report["chosen"] == {"min_component_voxels": 0, "et_min_voxels": 100_000}

    _, ckpt = load_checkpoint(path)
    assert ckpt["config"]["postprocess"] == report["chosen"] and ckpt["epoch"] == 1
    result = predict_case(path, find_cases(fake_brats_dir)[0]["image"], tmp_path / "seg.nii.gz")
    assert result["volumes_cm3"]["ET"] == 0 and result["postprocess"]["et_min_voxels"] == 100_000
    summary = evaluate(fake_brats_dir, path, split_file, tmp_path / "e", num_workers=0)
    assert summary["et_min_voxels"] == 100_000 and summary["dice"]["ET"]["mean"] == 0


# ---- old against new ------------------------------------------------------------------------------
def _write_csv(path, rows):
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def _rows(shift=0.0, volume=None):
    out = []
    for i in range(20):
        dice = 0.3 + 0.03 * i
        row = {"case_id": f"p{i}", **{f"dice_{r}": dice + shift for r in REGIONS}, **{f"hd95_{r}": 5.0 for r in REGIONS}}
        if volume is not None:
            row |= {**{f"pred_cm3_{r}": 10 + volume for r in REGIONS}, **{f"true_cm3_{r}": 10 for r in REGIONS}}
        out.append(row)
    return out


def test_paired_difference_sees_a_small_constant_gain_through_large_spread(tmp_path):
    old = _write_csv(tmp_path / "old.csv", _rows())
    rows = _rows(0.02)
    rows.reverse()                                 # the order of the patients does not matter
    rows[0]["hd95_ET"] = float("nan")
    result = paired_comparison(old, _write_csv(tmp_path / "new.csv", rows))
    et = result["dice"]["ET"]
    assert et["mean_difference"] == pytest.approx(0.02) and et["ci95"] == pytest.approx([0.02, 0.02])
    assert et["patients_better"] == 20 and et["interval_contains_zero"] is False
    assert et["old_below_half"] == 7 and result["dice"]["mean"]["mean_difference"] == pytest.approx(0.02)
    assert result["hd95_mm"]["ET"]["n"] == 19 and result["hd95_mm"]["ET"]["new_undefined"] == 1
    assert result["abs_volume_error_cm3"] is None       # the old file has no volumes
    assert "0'ı içeriyor" not in format_table(result)


def test_paired_difference_admits_when_nothing_was_shown(tmp_path):
    rows = _rows(0.0, volume=2)
    for i, row in enumerate(rows):
        row["dice_WT"] += 0.05 if i % 2 else -0.05
    result = paired_comparison(_write_csv(tmp_path / "old.csv", _rows(0.0, volume=-3)), _write_csv(tmp_path / "new.csv", rows))
    assert result["dice"]["WT"]["interval_contains_zero"] is True
    assert "0'ı içeriyor" in format_table(result)
    volume = result["abs_volume_error_cm3"]["TC"]       # |+2| instead of |-3|: one cm³ less error, for everyone
    assert volume["mean_difference"] == pytest.approx(-1) and volume["patients_better"] == 20


def test_paired_comparison_needs_the_same_patients(tmp_path):
    old = _write_csv(tmp_path / "old.csv", _rows())
    with pytest.raises(ValueError, match="1 only in the old"):
        paired_comparison(old, _write_csv(tmp_path / "new.csv", _rows()[1:]))


def test_bootstrap_interval_matches_theory():
    values = np.random.default_rng(0).normal(0, 1, 400)
    low, high = bootstrap_mean(values)["ci95"]
    half = 1.96 * values.std() / 20
    assert low == pytest.approx(values.mean() - half, abs=0.01) and high == pytest.approx(values.mean() + half, abs=0.01)


def test_published_csv_can_be_compared_with_itself():
    from pathlib import Path
    published = Path(__file__).resolve().parents[1] / "results/segresnet_brats2020/test_per_case.csv"
    result = paired_comparison(published, published)
    assert result["num_cases"] == 55 and result["dice"]["ET"]["old_below_half"] == 9
    assert result["dice"]["ET"]["mean_difference"] == 0


def test_model_card_no_longer_claims_what_a_flexible_model_can_do(flexible, fake_brats_dir, split_file, tmp_path):
    from src.brats.model_card import build_model_card

    summary = evaluate(fake_brats_dir, flexible, split_file, tmp_path, num_workers=0)
    card = build_model_card(summary, {"train_loss": [1.0]})
    assert "Dört sekansın dördü de gerekir" not in card and "eksik sekansla" in card.lower()
    assert "Dört sekansın dördü de gerekir" in build_model_card({**summary, "supports_missing": False}, {"train_loss": [1.0]})


def test_stored_limits_of_zero_do_not_change_how_a_model_is_scored(flexible, split_file, fake_brats_dir, tmp_path):
    """The same weights with and without a tuning record must tie, or the paired comparison favours the tuned file."""
    model, ckpt = load_checkpoint(flexible)
    tuned = tmp_path / "tuned.pt"
    save_checkpoint(tuned, model, {**ckpt["config"], "postprocess": {"min_component_voxels": 0, "et_min_voxels": 0}})
    for name, path in (("plain", flexible), ("tuned", tuned)):
        evaluate(fake_brats_dir, path, split_file, tmp_path / name, num_workers=0)
    result = paired_comparison(tmp_path / "plain/test_per_case.csv", tmp_path / "tuned/test_per_case.csv")
    assert all(d["mean_difference"] == 0 for d in result["dice"].values())
    # The volumes in the table of combinations are the nested ones a user would see, as in the normal evaluation.
    missing_table(fake_brats_dir, tuned, split_file, tmp_path / "tuned")
    with open(tmp_path / "tuned/test_per_case.csv", newline="") as fh:
        normal = {r["case_id"]: r["pred_cm3_TC"] for r in csv.DictReader(fh)}
    with open(tmp_path / "tuned/test_missing_per_case.csv", newline="") as fh:
        full = {r["case_id"]: r["pred_cm3_TC"] for r in csv.DictReader(fh) if r["modalities"] == "+".join(MODALITIES)}
    assert full == normal
