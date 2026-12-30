import numpy as np

from src.brats.et_threshold import CURRENT, choose, regions_at
from src.brats.postprocess import postprocess_regions


def _probabilities():
    p = np.zeros((3, 30, 30, 30), dtype=np.float32)
    p[1, 5:20, 5:20, 5:20] = 0.9
    p[0, 8:12, 8:12, 8:12] = 0.3
    p[2, 8:12, 8:12, 8:12] = 0.3            # 64 voxels: a small, uncertain ET
    p[2, 26:28, 26:28, 26:28] = 0.4         # a speck far from the tumour
    return p


def test_current_setting_is_what_v4_does():
    p = np.random.default_rng(0).random((3, 24, 24, 24))
    assert np.array_equal(regions_at(p, *CURRENT), postprocess_regions(p > 0.5, 100))


def test_a_lower_threshold_finds_a_small_et_but_not_a_lone_speck():
    p = _probabilities()
    assert regions_at(p, 0.2, 100)[2].sum() == 0
    core, whole, enhancing = regions_at(p, 0.2, 0)
    assert enhancing.sum() == 64 and core.sum() == 64
    assert not (enhancing & ~core & 1).any() and not (core & ~whole & 1).any()
    assert regions_at(p, 0.4, 0)[2].sum() == 0


def _rows(new_et, new_pred_empty=0, new_wt=0.9):
    rows = []
    for key, ets, invented, wt in ((CURRENT, [0.5] * 4 + [0.0, 0.0], 0, 0.9), ((0.3, 100), new_et, new_pred_empty, new_wt)):
        for n, et in enumerate(ets):
            rows.append(dict(case_id=f"p{n}", grade="3", threshold=key[0], et_blob=key[1], TC=0.8, WT=wt, ET=et, et_true_voxels=500, et_pred_voxels=9))
        rows.append(dict(case_id="empty", grade="2", threshold=key[0], et_blob=key[1], TC=0.8, WT=wt, ET=float(not invented),
                         et_true_voxels=0, et_pred_voxels=invented))
    return rows


def test_fewer_missed_is_accepted():
    result = choose(_rows([0.5] * 4 + [0.3, 0.3]))
    assert result["changed"] and result["chosen"] == {"threshold": 0.3, "et_blob": 100}
    assert result["lower_grade_et_present"] == 6


def test_the_setting_stays_without_evidence_or_with_harm():
    assert not choose(_rows([0.5] * 4 + [0.3, 0.0]))["changed"]                      # one patient is not evidence
    assert not choose(_rows([0.5] * 4 + [0.3, 0.3], new_pred_empty=5))["changed"]    # invents ET
    assert not choose(_rows([0.5] * 4 + [0.01, 0.01], new_wt=0.85))["changed"]       # common score falls
    assert choose(_rows([0.6] * 4 + [0.0, 0.0]))["changed"]                          # better in four patients
