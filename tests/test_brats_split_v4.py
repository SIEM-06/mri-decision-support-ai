"""Version 4 data: new file names, and nobody on both sides of the split."""

import shutil

import pytest

from src.brats.data import find_cases
from src.brats.split_v4 import SplitError, gli_patient, join, split_gli, split_utsw

UCSF = ["BraTS2021_00003", "BraTS2021_00004"]
OWN_TEST = {"BraTS20_Training_001": "BraTS2021_00001", "BraTS20_Training_002": "BraTS2021_00002"}
SCANS = [f"BraTS-GLI-{n:05d}-{visit:03d}" for n in range(200) for visit in range(2 if n % 5 == 0 else 1)]


def test_brats_2023_file_names_are_read_in_the_same_channel_order(fake_brats_dir, tmp_path):
    old = find_cases(fake_brats_dir)[0]
    folder = tmp_path / "BraTS-GLI-00002-000"
    folder.mkdir()
    for source, name in zip([*old["image"], old["label"]], ("t2f", "t1n", "t1c", "t2w", "seg")):
        suffix = ".nii.gz" if source.endswith(".gz") else ".nii"
        shutil.copy(source, folder / f"BraTS-GLI-00002-000-{name}{suffix}")
    (case,) = find_cases(tmp_path)
    assert case["case_id"] == "BraTS-GLI-00002-000"
    assert [p.rsplit("-", 1)[1].split(".")[0] for p in case["image"]] == ["t2f", "t1n", "t1c", "t2w"]
    assert "-seg." in case["label"]


def test_ucsf_is_left_out_and_the_old_test_patients_stay_test():
    groups = split_gli(SCANS, UCSF, OWN_TEST)
    assert {gli_patient(i) for i in groups["left_out"]} == {3, 4}
    assert {gli_patient(i) for i in groups["test"]} == {1, 2}
    assert sorted(i for ids in groups.values() for i in ids) == sorted(SCANS)
    assert 5 <= len({gli_patient(i) for i in groups["val"]}) <= 40


def test_all_scans_of_a_patient_share_a_group():
    groups = split_gli(SCANS, UCSF, OWN_TEST)
    where = {}
    for name, ids in groups.items():
        for i in ids:
            assert where.setdefault(gli_patient(i), name) == name


@pytest.mark.parametrize("own_test", [
    {**OWN_TEST, "BraTS20_Training_009": ""},                      # not in the table
    {**OWN_TEST, "BraTS20_Training_009": "BraTS2021_00999"},       # in the table, but not on disk
    {**OWN_TEST, "BraTS20_Training_009": "BraTS2021_00001"},       # two patients, one id
    {**OWN_TEST, "BraTS20_Training_009": "BraTS2021_00003"},       # claimed by UCSF as well
])
def test_an_uncertain_test_patient_stops_the_split(own_test):
    with pytest.raises(SplitError):
        split_gli(SCANS, UCSF, own_test)


def test_older_labels_do_not_train_but_may_test():
    older = ["BraTS-GLI-00001-000", "BraTS-GLI-00010-000"]
    groups = split_gli(SCANS, UCSF, OWN_TEST, older)
    assert {gli_patient(i) for i in groups["left_out"]} == {3, 4, 10}       # both scans of patient 10
    assert {gli_patient(i) for i in groups["test"]} == {1, 2}


def test_forgetting_the_ucsf_list_stops_the_split():
    with pytest.raises(SplitError):
        split_gli(SCANS, [], OWN_TEST)


def test_utsw_groups_have_every_grade_and_only_reviewed_test_patients():
    grades = {f"BT{n:04d}": "2" if n < 80 else "3" if n < 160 else "4" for n in range(400)}
    reviewed = {p for n, p in enumerate(grades) if n % 2}
    groups = split_utsw(grades, reviewed)
    assert sorted(p for ids in groups.values() for p in ids) == sorted(grades)
    assert set(groups["test"]) <= reviewed
    for grade, count in (("2", 80), ("3", 80), ("4", 240)):
        shares = [sum(grades[p] == grade for p in groups[g]) for g in ("train", "val", "test")]
        assert shares == [count * 65 // 100, count // 10, count // 4]
    assert split_utsw(dict(reversed(grades.items())), reviewed) == groups


def test_join_refuses_a_scan_in_two_groups():
    a = {"train": ["x"], "val": ["y"], "test": []}
    assert join(a, {"train": ["z"], "val": [], "test": ["w"]}) == {"train": ["x", "z"], "val": ["y"], "test": ["w"]}
    with pytest.raises(SplitError):
        join(a, {"train": [], "val": [], "test": ["x"]})
