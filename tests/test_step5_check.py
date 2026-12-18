"""Step 5 구현 점검 도구의 작은 부분들."""

import math

import numpy as np

from ariadne_nav.eval import step5_check as check


def test_logit_stats_uniform_and_peaked():
    mask = np.array([[True, True, True, False], [True, True, True, True]])
    logits = np.array([[0.0, 0.0, 0.0, 9.0], [5.0, 0.0, 0.0, 0.0]])
    s = check.logit_stats(logits, mask)
    # 첫 판단: 허용 후보 셋이 같은 점수 (막힌 후보의 점수는 무시)
    assert s["std"][0] == 0.0 and math.isclose(s["entropy_norm"][0], 1.0, rel_tol=1e-6)
    assert math.isclose(s["p_max"][0], 1 / 3, rel_tol=1e-6)
    # 둘째 판단: 목표(0번)가 다른 후보보다 5 높다
    assert s["goal_minus_rest"][1] == 5.0 and s["top_gap"][1] == 5.0 and s["entropy_norm"][1] < 0.5


def test_easy_board_makes_prior_map_exact_and_keeps_seeds_apart():
    ov = check.easy_overrides()
    maps = [h["prior_map"] for h in ov["hazards"] if "prior_map" in h]
    assert maps and all(m["prior_prob"] == 1.0 and m["map_error_rate"] == 0.0 for m in maps)
    assert ov["obs"]["candidate_features"] is True
    used = [range(0, 2050), range(900_000, 1_000_000), range(1_000_000, 1_005_000), range(2_000_000, 2_000_100)]
    for r in used:
        assert not set(check.EASY_TRAIN) & set(r) and not set(check.EASY_EVAL) & set(r)
    assert not set(check.EASY_TRAIN) & set(check.EASY_EVAL)
