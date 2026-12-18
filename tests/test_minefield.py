import numpy as np
import pytest

from ariadne_nav.config import load_config
from ariadne_nav.core.board import Terrain
from ariadne_nav.core.rules import check_ratio_rule
from ariadne_nav.core.world import Outcome, World
from ariadne_nav.eval import difficulty, step2
from ariadne_nav.eval.runner import ORDER, Episode, outcome_rates, play_random, run_random
from ariadne_nav.hazards.layers import _prior_map
from ariadne_nav.hazards.model import HazardSpec
from ariadne_nav.viz.episode import episode_frame, save_gallery, save_gif


def mine_cfg(**mine_overrides):
    cfg = load_config("debug_minefield")
    cfg["hazards"][0].update(mine_overrides)
    return cfg


def mines_of(world):
    return np.argwhere(world.layers[0].truth)


def fit_line(points):
    """가장 잘 맞는 직선의 중심, 방향, 점들의 최대 벗어남."""
    centre = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - centre)
    normal = vt[1]
    return centre, normal, np.abs((points - centre) @ normal).max()


def adjacent_open_cell(world):
    r, c = world.pos
    for dr, dc in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        cell = (r + dr, c + dc)
        if 0 <= cell[0] < 20 and 0 <= cell[1] < 20 and world.board.passable[cell]:
            return cell
    raise AssertionError("맞닿은 빈칸이 없다")


def test_board_matches_the_plan():
    w = World(load_config("debug_minefield"), 1)
    assert w.board.shape == (20, 20) and w.board.cell_m == 10.0
    assert w.mode == "survival"
    assert w.max_ticks == 20
    assert w.zone.circles[0].r == pytest.approx(9.0)
    assert w.zone.circles[-1].r == pytest.approx(3.96)


def test_terrain_is_mostly_grass_without_roads():
    terrain = np.stack([World(load_config("debug_minefield"), s).board.terrain for s in range(20)])
    assert (terrain == int(Terrain.ROAD)).sum() == 0
    assert (terrain == int(Terrain.GRASS)).mean() > 0.75
    assert 0.0 < (terrain == int(Terrain.WATER)).mean() < 0.1


@pytest.mark.parametrize("seed", range(10))
def test_mines_are_on_passable_cells_away_from_spawn(seed):
    w = World(load_config("debug_minefield"), seed)
    cells = mines_of(w)
    assert len(cells) > 0
    assert w.board.passable[cells[:, 0], cells[:, 1]].all()
    assert (np.hypot(*(cells - np.array(w.pos)).T) > 2.0).all()


def test_mines_form_a_line():
    placement = {**mine_cfg()["hazards"][0]["placement"], "bands": [1, 1]}
    for seed in range(15):
        cells = mines_of(World(mine_cfg(placement=placement), seed))
        if len(cells) >= 4:
            assert fit_line(cells.astype(float))[2] <= 1.0


def test_band_crosses_the_way_to_the_last_circle():
    placement = {**mine_cfg()["hazards"][0]["placement"], "bands": [1, 1]}
    crossed = checked = 0
    for seed in range(60):
        w = World(mine_cfg(placement=placement), seed)
        focus = np.array(w.zone.final_center)
        start = np.array(w.pos, dtype=float)
        cells = mines_of(w).astype(float)
        if np.hypot(*(focus - start)) < 8.0 or len(cells) < 4:
            continue
        centre, normal, _ = fit_line(cells)
        checked += 1
        crossed += (start - centre) @ normal * ((focus - centre) @ normal) < 0
    assert checked >= 10
    assert crossed / checked >= 0.8


def test_band_always_leaves_gaps():
    placement = {**mine_cfg()["hazards"][0]["placement"], "bands": [1, 1], "angle_jitter_deg": 0.0}
    for seed in range(10):
        cells = mines_of(World(mine_cfg(placement=placement, count_per_km2=100_000.0), seed))
        assert len(cells) <= 0.7 * 29


def test_same_seed_same_mines_and_map():
    a, b = World(load_config("debug_minefield"), 4), World(load_config("debug_minefield"), 4)
    assert np.array_equal(a.layers[0].truth, b.layers[0].truth)
    assert np.array_equal(a.layers[0].prior, b.layers[0].prior)


def test_prior_error_rate_matches_the_setting():
    rng = np.random.default_rng(0)
    # 어긋난 표시가 다른 지뢰에 겹치지 않게 떨어뜨려 둔다
    cells = np.stack(np.meshgrid(np.arange(3, 400, 6), np.arange(3, 400, 6), indexing="ij"), axis=-1).reshape(-1, 2)
    pcfg = {"prior_prob": 0.8, "map_error_rate": 0.3, "shift_share": 0.5, "shift_cells": 2}
    prior = _prior_map(cells, (400, 400), pcfg, rng)
    unmarked = (prior[cells[:, 0], cells[:, 1]] == 0.0).mean()
    assert unmarked == pytest.approx(0.3, abs=0.02)
    extra = (prior > 0).sum() - (prior[cells[:, 0], cells[:, 1]] > 0).sum()
    assert extra / len(cells) == pytest.approx(0.15, abs=0.02)


def test_shifted_marks_stay_near_a_real_mine():
    rng = np.random.default_rng(1)
    cells = np.array([[50, 50]])
    pcfg = {"prior_prob": 0.8, "map_error_rate": 1.0, "shift_share": 1.0, "shift_cells": 2}
    prior = _prior_map(cells, (100, 100), pcfg, rng)
    marks = np.argwhere(prior > 0)
    assert len(marks) == 1
    assert 0 < np.abs(marks - cells).max() <= 2


def test_walking_onto_a_mine_kills_in_that_tick():
    w = World(load_config("debug_minefield"), 3)
    w.board.move_cost[:] = 1.0
    target = adjacent_open_cell(w)
    w.layers[0].truth[:] = False
    w.layers[0].truth[target] = True
    w.path = [target]
    w.tick()
    assert w.outcome is Outcome.DEAD_INSTANT


def test_zone_damage_only_outside_the_circle():
    cfg = mine_cfg(count_per_km2=0.0)
    w = World(cfg, 5)
    w.pos = tuple(int(x) for x in np.argwhere(w.zone.current_mask(1) & w.board.passable)[0])
    assert w.tick().damage == 0.0
    w.pos = tuple(int(x) for x in np.argwhere(~w.zone.current_mask(2) & w.board.passable)[0])
    assert w.tick().damage == cfg["zone"]["outside_damage"][0]


def test_ending_outside_the_last_circle_is_a_failure():
    w = World(mine_cfg(count_per_km2=0.0), 5)
    w.pos = tuple(int(x) for x in np.argwhere(~w.zone.current_mask(20))[0])
    w.hp = 1e9
    while not w.done:
        w.tick()
    assert w.outcome is Outcome.ENDED_OUTSIDE


def test_finding_a_mine_confirms_it_and_raises_the_area_around_it():
    w = World(mine_cfg(detect_prob=1.0), 3)
    layer = w.layers[0]
    layer.truth[:] = False
    layer.belief.prob[:] = 0.0
    layer.belief.confirmed[:] = False
    target = adjacent_open_cell(w)
    layer.truth[target] = True
    far = (target[0] + 2, target[1]) if target[0] + 2 < 20 else (target[0] - 2, target[1])
    outside = (0, 0) if max(abs(target[0]), abs(target[1])) > 4 else (19, 19)
    found = w._sense()
    assert found == 1
    assert layer.belief.confirmed[target] and layer.belief.prob[target] == 1.0
    assert layer.belief.prob[far] > 0.0
    assert layer.belief.prob[outside] == 0.0


def test_looking_without_finding_lowers_the_probability():
    w = World(mine_cfg(detect_prob=1.0), 3)
    layer = w.layers[0]
    layer.truth[:] = False
    target = adjacent_open_cell(w)
    layer.belief.prob[target] = 0.8
    w._sense()
    assert layer.belief.prob[target] == 0.0


def test_a_cell_walked_on_is_known_to_be_clear():
    w = World(mine_cfg(detect_prob=0.0), 3)
    w.board.move_cost[:] = 1.0
    layer = w.layers[0]
    layer.truth[:] = False
    target = adjacent_open_cell(w)
    layer.belief.prob[target] = 0.8
    w.path = [target]
    w.tick()
    assert w.pos == target
    assert layer.belief.prob[target] == 0.0


def test_ratio_rule_passes_for_mines():
    w = World(load_config("debug_minefield"), 1)
    assert w.rule_warnings == []


def ratio_problems(range_m, detect_m=10.0):
    w = World(load_config("debug_minefield"), 1)
    spec = HazardSpec.from_config({
        "name": "enemy", "visibility": "HIDDEN", "shape": "POINT", "dynamics": "MOVE",
        "damage": "LETHAL_PROB", "severity": 4, "range_m": range_m,
    })
    return check_ratio_rule({"sight": {"threat_detect_m": detect_m}}, w.zone, 10.0, [spec])


def test_ratio_rule_catches_threat_longer_than_last_circle():
    assert any("마지막 안전구역" in p for p in ratio_problems(500.0))


def test_ratio_rule_catches_threat_shorter_than_detection():
    assert any("탐지 거리" in p for p in ratio_problems(30.0, detect_m=35.0))


def test_ratio_rule_accepts_the_right_order():
    assert ratio_problems(30.0, detect_m=20.0) == []


def test_random_episode_is_repeatable():
    a, _ = play_random("debug_minefield", 7)
    b, _ = play_random("debug_minefield", 7)
    assert a == b


def test_outcome_rates_sum_to_one():
    rates = outcome_rates(run_random("debug_minefield", range(10)))
    assert sum(rates[o] for o in ORDER) == pytest.approx(1.0)


def test_mine_on_map_is_recorded():
    episodes = run_random("debug_minefield", range(1000, 1100))
    mines = [e for e in episodes if e.outcome is Outcome.DEAD_INSTANT]
    assert mines and all(e.mine_on_map is not None for e in mines)
    assert all(e.mine_on_map is None for e in episodes if e.outcome is not Outcome.DEAD_INSTANT)


def test_step2_uses_development_seeds_only():
    used = [*step2.GALLERY_SEEDS, *step2.REPORT_SEEDS, *difficulty.TUNE_SEEDS]
    assert max(used) < 900_000
    assert not set(step2.REPORT_SEEDS) & set(difficulty.TUNE_SEEDS)


def test_examples_cover_each_kind_of_result():
    make = lambda s, o: Episode(s, o, 20, 0.0, None)
    episodes = [make(1, Outcome.SUCCESS), make(2, Outcome.DEAD_INSTANT), make(3, Outcome.ENDED_OUTSIDE)]
    assert step2.pick_examples(episodes) == [1, 2, 3]


def test_gallery_and_gif_files_are_written(tmp_path):
    cfg = load_config("debug_minefield")
    save_gallery(cfg, [1, 2], tmp_path / "g.png")
    assert (tmp_path / "g.png").stat().st_size > 0
    frame = episode_frame(World(cfg, 1))
    save_gif([frame, frame], tmp_path / "e.gif")
    assert (tmp_path / "e.gif").stat().st_size > 0


def test_chain_board_has_a_next_after_next():
    w = World(load_config("debug_chain"), 1)
    assert w.board.shape == (32, 32)
    assert w.zone.num_stages == 3
    assert w.max_ticks == 36
    radii = [c.r for c in w.zone.circles]
    assert radii == sorted(radii, reverse=True)
    assert w.rule_warnings == []
    # 앞으로의 구역은 공개되지 않는다
    assert len(w.zone.future_masks(0)) == 2
