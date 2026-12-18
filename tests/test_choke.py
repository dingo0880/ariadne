import numpy as np
import pytest

from ariadne_nav.agents.oracle import Oracle
from ariadne_nav.config import load_config
from ariadne_nav.core.board import Terrain
from ariadne_nav.core.world import World
from ariadne_nav.env.observation import ObservationBuilder
from ariadne_nav.hazards.chokepoints import chokepoint_map
from ariadne_nav.rng import make_streams
from tests.conftest import grass, make_board


def wall_board(cfg):
    """가로로 긴 벽에 틈이 하나 있는 판."""
    t = grass(32)
    t[16, :] = int(Terrain.WATER)
    t[16, 8] = int(Terrain.GRASS)
    return make_board(cfg, t)


def choke(cfg, seed=0):
    board = wall_board(cfg)
    start = np.zeros((32, 32), dtype=bool)
    start[24:, :] = True
    return chokepoint_map(board, start, (6.0, 16.0), 60, 3, 30.0, np.random.default_rng(seed))


def test_gap_gets_the_highest_score(cfg):
    score, _, _ = choke(cfg)
    r, c = np.unravel_index(score.argmax(), score.shape)
    assert abs(r - 16) <= 3 and abs(c - 8) <= 3


def test_flow_goes_through_the_gap_toward_the_goal(cfg):
    _, flow_y, _ = choke(cfg)
    assert flow_y[16, 8] < 0


def test_blocked_cells_and_the_goal_area_score_zero(cfg):
    score, _, _ = choke(cfg)
    assert score[16, 20] == 0.0
    assert score[6, 16] == 0.0


def rules_cfg(**spawn):
    cfg = load_config("debug_choke")
    cfg["spawn"].update(spawn)
    return cfg


@pytest.mark.parametrize("seed", range(12))
def test_spawn_follows_the_rules(seed):
    cfg = load_config("debug_choke")
    w = World(cfg, seed)
    rules = cfg["spawn"]
    assert w.board.passable[w.pos] and w.reachable[w.pos]
    assert w.zone.current_mask(0)[w.pos]
    centre = w.zone.final_center
    assert np.hypot(w.pos[0] - centre[0], w.pos[1] - centre[1]) >= rules["min_goal_distance_m"] / w.board.cell_m
    mines = np.argwhere(w.layers[0].truth)
    assert (np.hypot(*(mines - np.array(w.pos)).T) > rules["hazard_clearance_m"] / w.board.cell_m).all()


def test_oracle_can_always_survive_from_the_chosen_spawn():
    cfg = load_config("debug_choke")
    assert all(Oracle(cfg, seed).solvable() for seed in range(30))


def test_impossible_spawn_rules_are_reported():
    with pytest.raises(RuntimeError):
        World(rules_cfg(min_goal_distance_m=100000.0), 1)


def test_mines_do_not_depend_on_where_the_agent_starts():
    a = World(load_config("debug_choke"), 3)
    b = World(rules_cfg(min_goal_distance_m=40.0), 3)
    assert np.array_equal(a.layers[0].truth, b.layers[0].truth)


def test_mines_sit_on_busier_cells_than_a_random_cell():
    cfg = load_config("debug_choke")
    ratios = []
    for seed in range(20):
        w = World(cfg, seed)
        rng = np.random.default_rng(seed)
        score, _, _ = chokepoint_map(w.board, w.zone.current_mask(0), w.zone.final_center, 60, 3, 35.0, rng)
        ratios.append(score[w.layers[0].truth].mean() / score[w.board.passable].mean())
    assert np.mean(ratios) > 1.2


def test_rebuilding_a_map_changes_it():
    a, b = make_streams(5), make_streams(5, attempt=1)
    assert a.terrain.random() != b.terrain.random()
    assert make_streams(5, attempt=0).terrain.random() == make_streams(5).terrain.random()


def test_same_seed_same_board_with_rules():
    a, b = World(load_config("debug_choke"), 9), World(load_config("debug_choke"), 9)
    assert a.pos == b.pos and np.array_equal(a.layers[0].truth, b.layers[0].truth)


@pytest.mark.parametrize("seed", range(4))
def test_off_map_mines_do_not_change_the_observation(seed):
    cfg = load_config("debug_choke")
    a, b = World(cfg, seed), World(cfg, seed)
    layer = b.layers[0]
    layer.truth[layer.truth & (layer.prior == 0.0)] = False
    ba, bb = ObservationBuilder(a.board, cfg), ObservationBuilder(b.board, cfg)
    for _ in range(20):
        oa, ob = ba.build(a.public_view()), bb.build(b.public_view())
        assert all(np.array_equal(oa[k], ob[k]) for k in oa)
        ea, eb = a.tick(), b.tick()
        if ea.discovered or eb.discovered or a.done or b.done:
            break


def test_old_boards_still_pick_the_spawn_first():
    w = World(load_config("debug_chain"), 1)
    assert w.spawn_tries == 1 and w.rerolls == 0
