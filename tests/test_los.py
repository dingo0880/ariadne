import numpy as np

from ariadne_nav.core.board import Terrain
from ariadne_nav.sensing.los import Viewshed, disc_cells, line_of_sight
from tests.conftest import grass, make_board

EYE = 1.7


def view(board, cell, sight_m=200.0, forest=2):
    return Viewshed(board, sight_m, EYE, forest).compute(cell)


def test_flat_ground_sees_everything_in_radius(cfg):
    board = make_board(cfg, grass(41))
    v = view(board, (20, 20), 100.0)
    assert v[20, 30] and v[10, 20] and v[27, 27]
    assert not v[20, 32]
    yy, xx = np.mgrid[0:41, 0:41]
    assert not v[(yy - 20) ** 2 + (xx - 20) ** 2 > 11**2].any()


def test_ridge_hides_what_is_behind(cfg):
    n = 41
    h = np.zeros((n, n), dtype=np.float32)
    h[:, 25:27] = 30.0
    board = make_board(cfg, grass(n), h)
    v = view(board, (20, 20))
    assert v[20, 24]
    assert v[20, 25]
    assert not v[20, 32]
    assert not line_of_sight(board, (20, 20), (20, 32), EYE, 2)


def test_high_ground_sees_far_and_is_seen_from_far(cfg):
    n = 41
    h = np.zeros((n, n), dtype=np.float32)
    h[:, 25:27] = 30.0
    h[20, 32] = 100.0
    board = make_board(cfg, grass(n), h)
    assert view(board, (20, 20))[20, 32]
    assert view(board, (20, 32))[20, 20]
    assert line_of_sight(board, (20, 20), (20, 32), EYE, 2)


def test_forest_blocks_after_two_cells(cfg):
    t = grass(31)
    t[:, 15:18] = int(Terrain.FOREST)
    board = make_board(cfg, t)
    v = view(board, (15, 10))
    assert v[15, 15] and v[15, 16]
    assert not v[15, 17]
    assert not v[15, 18]
    assert not line_of_sight(board, (15, 10), (15, 20), EYE, 2)

    t = grass(31)
    t[:, 15] = int(Terrain.FOREST)
    board = make_board(cfg, t)
    assert view(board, (15, 10))[15, 20]


def test_water_does_not_block(cfg):
    t = grass(31)
    t[:, 15:20] = int(Terrain.WATER)
    board = make_board(cfg, t)
    assert view(board, (15, 10))[15, 25]


def test_wall_always_blocks(cfg):
    t = grass(31)
    t[:, 15] = int(Terrain.WALL)
    board = make_board(cfg, t)
    v = view(board, (15, 10))
    assert v[15, 15]
    assert not v[15, 16:].any()


def test_door_blocks_unless_standing_on_it(cfg):
    t = grass(31)
    t[:, 15] = int(Terrain.WALL)
    t[15, 15] = int(Terrain.DOOR)
    board = make_board(cfg, t)
    assert not view(board, (15, 10))[15, 20]
    on_door = view(board, (15, 15))
    assert on_door[15, 10] and on_door[15, 20]


def test_sight_cannot_slip_through_diagonal_wall_gap(cfg):
    t = grass(21)
    t[10, 11] = int(Terrain.WALL)
    t[11, 10] = int(Terrain.WALL)
    board = make_board(cfg, t)
    assert not view(board, (11, 11), 60.0)[10, 10]
    assert not line_of_sight(board, (11, 11), (10, 10), EYE, 2)


def test_line_of_sight_is_symmetric(cfg):
    rng = np.random.default_rng(0)
    n = 32
    h = rng.uniform(0, 20, (n, n)).astype(np.float32)
    t = grass(n)
    t[rng.random((n, n)) < 0.2] = int(Terrain.FOREST)
    t[rng.random((n, n)) < 0.05] = int(Terrain.WALL)
    board = make_board(cfg, t, h)
    for _ in range(300):
        a = tuple(int(x) for x in rng.integers(0, n, 2))
        b = tuple(int(x) for x in rng.integers(0, n, 2))
        assert line_of_sight(board, a, b, EYE, 2) == line_of_sight(board, b, a, EYE, 2)


def test_view_at_board_edge(cfg):
    board = make_board(cfg, grass(20))
    v = view(board, (0, 0), 50.0)
    assert v.shape == (20, 20) and v[0, 0] and v[3, 3]


def test_disc_cells_are_clipped_to_board():
    rr, cc = disc_cells((10, 10), (0, 0), 2)
    assert rr.min() >= 0 and cc.min() >= 0
    assert rr.size == 8


def test_radius_one_covers_all_eight_neighbours():
    rr, _ = disc_cells((10, 10), (5, 5), 1)
    assert rr.size == 9
