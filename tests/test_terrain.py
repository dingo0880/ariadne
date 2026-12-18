import numpy as np
import pytest

from ariadne_nav.config import load_config
from ariadne_nav.core.board import Terrain
from ariadne_nav.rng import make_streams
from ariadne_nav.terrain.costs import move_cost_map, slope_map
from ariadne_nav.terrain.generator import generate_outdoor
from tests.conftest import grass


def board_of(size, seed):
    cfg = load_config("step1_demo", {"board": {"size": size}})
    return generate_outdoor(cfg, make_streams(seed).terrain)


def test_same_seed_same_board():
    a, b = board_of(64, 3), board_of(64, 3)
    assert np.array_equal(a.terrain, b.terrain)
    assert np.array_equal(a.height_m, b.height_m)


def test_different_seed_different_board():
    assert not np.array_equal(board_of(64, 3).height_m, board_of(64, 4).height_m)


@pytest.mark.parametrize("size", [20, 64, 256, 512])
def test_terrain_ratio_does_not_depend_on_board_size(size):
    terrain = np.stack([board_of(size, s).terrain for s in range(4)])
    assert 0.07 <= (terrain == int(Terrain.WATER)).mean() <= 0.10
    assert 0.16 <= (terrain == int(Terrain.FOREST)).mean() <= 0.20


def test_height_is_in_metres_and_not_rescaled_per_board():
    relief = load_config("step1_demo")["terrain"]["relief_m"]
    for size in (20, 256):
        h = board_of(size, 1).height_m
        assert h.min() >= 0.0 and h.max() <= relief
    # 작은 판을 0~최대로 늘려 놓으면 경사가 커지므로 범위가 전체보다 좁아야 한다
    assert np.ptp(board_of(20, 1).height_m) < 0.8 * relief


def test_move_cost_table(cfg):
    t = grass(4, len(Terrain))
    for i, kind in enumerate(Terrain):
        t[:, i] = int(kind)
    cost = move_cost_map(t, np.zeros(t.shape, dtype=np.float32), 10.0, cfg)
    row = cost[0]
    assert row[Terrain.GRASS] == 1.5
    assert row[Terrain.ROAD] == 1.0
    assert row[Terrain.FOREST] == 2.0
    assert np.isinf(row[Terrain.WATER])
    assert np.isinf(row[Terrain.WALL])
    assert row[Terrain.DOOR] == 1.0
    assert row[Terrain.FLOOR] == 1.0
    assert row[Terrain.STAIRS] == 2.0
    assert row[Terrain.ALLEY] == 1.0


def test_uphill_costs_more_and_cliff_is_blocked(cfg):
    n = 12
    gentle = np.tile(np.arange(n, dtype=np.float32) * 2.0, (n, 1))
    cost = move_cost_map(grass(n), gentle, 10.0, cfg)
    assert np.isclose(cost[6, 6], 1.5 + cfg["slope"]["uphill_k"] * 0.2)

    cliff = np.zeros((n, n), dtype=np.float32)
    cliff[:, n // 2 :] = 100.0
    cost = move_cost_map(grass(n), cliff, 10.0, cfg)
    assert np.isinf(cost[6, n // 2])
    assert slope_map(cliff, 10.0)[6, n // 2] > cfg["slope"]["max_slope"]


def test_slope_is_ignored_indoors(cfg):
    n = 8
    t = np.full((n, n), int(Terrain.FLOOR), dtype=np.int8)
    ramp = np.tile(np.arange(n, dtype=np.float32) * 50.0, (n, 1))
    assert (move_cost_map(t, ramp, 10.0, cfg) == 1.0).all()
