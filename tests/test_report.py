import numpy as np
import pytest

from ariadne_nav.core.world import Outcome
from ariadne_nav.eval.report import Paired, by_method, method_table, paired, save_compare, wilson
from ariadne_nav.eval.runner import SURVIVAL_METHODS as METHODS, Episode, evaluate
from ariadne_nav.eval.filter_check import check_seed
from ariadne_nav.eval.step3 import pick_compare_seeds, record_compare


def make(method, seed, ok):
    return Episode(seed, Outcome.SUCCESS if ok else Outcome.ENDED_OUTSIDE, 20, 100.0, None, method)


def test_wilson_interval_contains_the_rate():
    low, high = wilson(50, 100)
    assert low < 0.5 < high
    assert wilson(0, 100)[0] == 0.0
    assert wilson(100, 100)[1] == pytest.approx(1.0)


def test_paired_counts_only_maps_where_results_differ():
    a = [make("x", s, ok) for s, ok in enumerate([True, True, False, False])]
    b = [make("y", s, ok) for s, ok in enumerate([True, False, False, True])]
    result = paired(a, b)
    assert (result.wins, result.losses, result.total) == (1, 1, 4)
    assert result.difference == 0.0
    assert result.p_value == 1.0


def test_paired_refuses_different_seeds():
    with pytest.raises(ValueError):
        paired([make("x", 1, True)], [make("y", 2, True)])


def test_paired_p_value_is_small_for_one_sided_results():
    assert Paired(20, 1, 200).p_value < 0.001
    assert Paired(0, 0, 200).p_value == 1.0


def test_compare_seed_picks():
    episodes = [make("greedy", 1, False), make("escape_k2", 1, True), make("greedy", 2, True), make("escape_k2", 2, False)]
    assert pick_compare_seeds(episodes, ("greedy", "escape_k2")) == ([1], [2])


def test_tables_and_figures_from_a_small_run(tmp_path):
    episodes = evaluate("debug_minefield", METHODS, range(1000, 1006), workers=1)
    lines = method_table(episodes)
    assert len(lines) == 2 + len(METHODS)
    save_compare(episodes, tmp_path / "c.png", "시험")
    assert (tmp_path / "c.png").stat().st_size > 0


def test_compare_gif_is_written(tmp_path):
    record_compare("debug_minefield", 1000, ("greedy", "escape_k2"), tmp_path / "x.gif")
    assert (tmp_path / "x.gif").stat().st_size > 0


def test_filter_check_runs():
    result = check_seed(("debug_minefield", 1000))
    assert 0 <= result.blocked <= result.decisions


def test_goal_board_report_has_no_center_method(tmp_path):
    """목표형 판에는 가운데로 가기가 없다. 표와 비교가 그 방법을 찾으면 안 된다."""
    from ariadne_nav.core.world import Outcome
    from ariadne_nav.eval.report import method_table, paired_lines, read_results, write_results
    from ariadne_nav.eval.runner import GOAL_METHODS, Episode

    episodes = [
        Episode(seed, Outcome.DEAD_LETHAL if seed % 2 else Outcome.SUCCESS, 30, 0.0, None, method, 12 if seed % 2 else None, 1.5, 3, "patrol" if seed % 2 else None)
        for method in GOAL_METHODS
        for seed in range(4)
    ]
    assert any("Greedy" in line for line in method_table(episodes))
    assert any("막다른 상태 회피" in line for line in paired_lines(episodes))
    path = tmp_path / "results.csv"
    write_results(episodes, path)
    loaded = read_results(path)
    assert [(e.method, e.seed, e.outcome, e.dead_tick, e.killer) for e in loaded] == [
        (e.method, e.seed, e.outcome, e.dead_tick, e.killer) for e in sorted(episodes, key=lambda x: (GOAL_METHODS.index(x.method), x.seed))
    ]
