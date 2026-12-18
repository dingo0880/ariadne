"""추출기 분리 짧은 비교 실험의 계산 함수 (eval/step5_split.py)."""

import numpy as np
import pytest

from ariadne_nav.eval.step5_split import predicted_coef, prob_stats


def _data(mask, greedy):
    return {"mask": np.asarray(mask, dtype=bool), "greedy": np.asarray(greedy)}


def test_prob_stats_of_the_same_uniform_policy():
    mask = [[True, True, True, False], [True, False, True, True]]
    p = np.where(mask, 1 / 3, 0.0)
    s = prob_stats(p, p, _data(mask, [0, 2]), np.array([True, True]))
    assert s["tv_from_initial"] == pytest.approx(0.0)
    assert s["kl_from_initial"] == pytest.approx(0.0)
    assert s["entropy_norm"] == pytest.approx(1.0)
    assert s["p_max"] == pytest.approx(1 / 3)
    assert s["p_goal"] == pytest.approx(1 / 3)


def test_prob_stats_counts_moved_mass_only_on_allowed_candidates():
    mask = [[True, True, False]]
    p0 = np.array([[0.5, 0.5, 0.0]])
    p = np.array([[0.9, 0.1, 0.0]])
    s = prob_stats(p, p0, _data(mask, [1]), np.array([True]))
    assert s["tv_from_initial"] == pytest.approx(0.4)
    assert s["argmax_goal"] == 1.0
    assert s["argmax_greedy"] == 0.0
    assert s["kl_from_initial"] == pytest.approx(0.9 * np.log(1.8) + 0.1 * np.log(0.2))


def test_predicted_clip_coefficient_scales_only_the_value_term():
    rows = [{"g_pi_side": 0.1, "g_val": 10.0}]
    big = predicted_coef(rows, 0.5, 0.5, 0.5)[0]
    assert big == pytest.approx(0.5 / (np.sqrt(0.01 + 100.0) + 1e-6))
    small = predicted_coef(rows, 0.001, 0.5, 0.5)[0]
    assert small == 1.0
