"""Step 5 진단 도구의 작은 부분들."""

import csv

import pytest

from ariadne_nav.eval import step5_diag as diag


def test_write_rows_keeps_columns_when_appending_rows_with_fewer_fields(tmp_path):
    path = tmp_path / "rows.csv"
    diag.write_rows(path, [{"a": 1, "clue": 0.5, "z": "x"}])
    diag.write_rows(path, [{"a": 2, "z": "y"}], append=True)  # clue 열이 없는 줄
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows[1] == {"a": "2", "clue": "", "z": "y"}


def test_pair_counts_wins_and_losses_on_same_boards():
    a = {("retreat", 1): True, ("retreat", 2): False, ("cqb", 1): True}
    b = {("retreat", 1): False, ("retreat", 2): False, ("cqb", 1): True}
    p = diag.pair(a, b)
    assert (p.wins, p.losses, p.total) == (1, 0, 3)
    with pytest.raises(ValueError):
        diag.pair(a, {("retreat", 1): True})


def test_cause_labels():
    assert diag._cause("SUCCESS", "", "") == ""
    assert diag._cause("DEAD_INSTANT", "mine", "") == "mine"
    assert diag._cause("DEAD_HAZARD", "", "hot_zone") == "누적 피해(hot_zone)"
    assert diag._cause("TIMEOUT", "", "") == "시간 초과"


def test_boards_use_only_validation_seeds_of_training_scenarios():
    from ariadne_nav.rl import board_cache
    from ariadne_nav.rl.settings import load_rl_config, seed_range

    cfg = load_rl_config("ppo_main")
    try:
        found = diag.boards(cfg, limit=2)
    except FileNotFoundError:
        pytest.skip("판 캐시가 없습니다")
    val = seed_range(cfg, "validation")
    assert {s for s, _, _ in found} == set(cfg["train_scenarios"])
    assert all(seed in val for _, seed, _ in found)
    assert all(isinstance(v, board_cache.Verdict) for _, _, v in found)


def test_boards_compare_role_uses_only_compare_seeds():
    from ariadne_nav.rl.settings import load_rl_config, seed_range

    cfg = load_rl_config("ppo_path_risk")
    try:
        found = diag.boards(cfg, limit=2, role="compare")
    except FileNotFoundError:
        pytest.skip("판 캐시가 없습니다")
    span, val = seed_range(cfg, "compare"), seed_range(cfg, "validation")
    assert {s for s, _, _ in found} == set(cfg["train_scenarios"])
    assert all(seed in span and seed not in val for _, seed, _ in found)
    with pytest.raises(ValueError):
        diag.boards(cfg, limit=1, role="train")


def test_judge_passes_only_when_lower_bound_is_above_zero():
    keys = [("retreat", i) for i in range(50)] + [("cqb", i) for i in range(50)]
    base = {k: i % 2 == 0 for i, k in enumerate(keys)}
    better = dict(base)
    for k in keys[1:40:2]:  # 진 판 중 20판을 이긴다
        better[k] = True
    same = dict(base)
    succ = {"a": better, "b": base, "c": same}
    win = diag.judge("1", "t", "a", "b", succ, ["retreat", "cqb"])
    assert (win["wins"], win["losses"], win["total"]) == (20, 0, 100) and win["passed"]
    assert win["per_scenario"]["retreat"]["wins"] == 20 and win["per_scenario"]["cqb"]["wins"] == 0
    tie = diag.judge("2", "t", "c", "b", succ, ["retreat", "cqb"])
    assert tie["difference"] == 0 and not tie["passed"]
