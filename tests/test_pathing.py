import numpy as np

from ariadne_nav.core.board import Terrain
from ariadne_nav.core.pathing import largest_component, plan_path
from tests.conftest import grass, make_board


def assert_legal(board, start, path):
    """지나간 칸이 전부 통행 가능하고, 걸음마다 이웃 칸이며, 모서리를 스치지 않는다."""
    prev = start
    for cell in path:
        assert np.isfinite(board.move_cost[cell])
        dr, dc = abs(cell[0] - prev[0]), abs(cell[1] - prev[1])
        assert max(dr, dc) == 1
        if dr and dc:
            assert np.isfinite(board.move_cost[prev[0], cell[1]])
            assert np.isfinite(board.move_cost[cell[0], prev[1]])
        prev = cell


def test_goes_around_wall(cfg):
    t = grass(20)
    t[10, 0:18] = int(Terrain.WALL)
    board = make_board(cfg, t)
    path = plan_path(board.move_cost, (2, 2), (18, 2))
    assert path[-1] == (18, 2)
    assert_legal(board, (2, 2), path)
    assert any(c >= 18 for _, c in path)


def test_never_crosses_water_without_bridge(cfg):
    t = grass(20)
    t[:, 10] = int(Terrain.WATER)
    board = make_board(cfg, t)
    assert plan_path(board.move_cost, (5, 2), (5, 18)) == []

    t[12, 10] = int(Terrain.ROAD)
    board = make_board(cfg, t)
    path = plan_path(board.move_cost, (5, 2), (5, 18))
    assert (12, 10) in path
    assert_legal(board, (5, 2), path)


def test_never_crosses_cliff(cfg):
    n = 20
    h = np.zeros((n, n), dtype=np.float32)
    h[:, 10:] = 200.0
    board = make_board(cfg, grass(n), h)
    assert plan_path(board.move_cost, (5, 2), (5, 18)) == []


def test_never_squeezes_between_diagonal_walls(cfg):
    t = grass(9)
    t[4, 3] = int(Terrain.WALL)
    t[3, 4] = int(Terrain.WALL)
    # 왼쪽 위와 오른쪽 아래를 대각선 벽으로 완전히 가른다
    for i in range(9):
        t[i, 7 - i if 7 - i >= 0 else 0] = int(Terrain.WALL)
    t[8, 0] = int(Terrain.WALL)
    board = make_board(cfg, t)
    assert plan_path(board.move_cost, (1, 1), (7, 7)) == []


def test_diagonal_pinch_with_a_way_around_stays_legal(cfg):
    t = grass(12)
    t[5, 5] = int(Terrain.WALL)
    t[4, 6] = int(Terrain.WALL)
    board = make_board(cfg, t)
    path = plan_path(board.move_cost, (6, 4), (3, 7))
    assert path[-1] == (3, 7)
    assert_legal(board, (6, 4), path)


def test_avoids_known_risk(cfg):
    t = grass(21)
    board = make_board(cfg, t)
    risk = np.zeros((21, 21), dtype=np.float32)
    risk[8:13, 8:13] = 1.0
    direct = plan_path(board.move_cost, (10, 2), (10, 18))
    around = plan_path(board.move_cost, (10, 2), (10, 18), risk, 20.0)
    assert any(risk[c] > 0 for c in direct)
    assert not any(risk[c] > 0 for c in around)


def test_start_equals_goal_and_blocked_goal(cfg):
    t = grass(6)
    t[3, 3] = int(Terrain.WALL)
    board = make_board(cfg, t)
    assert plan_path(board.move_cost, (1, 1), (1, 1)) == []
    assert plan_path(board.move_cost, (1, 1), (3, 3)) == []


def test_largest_component():
    p = np.zeros((6, 6), dtype=bool)
    p[0, 0] = True
    p[3:, 3:] = True
    comp = largest_component(p)
    assert comp.sum() == 9 and not comp[0, 0]
    assert not largest_component(np.zeros((3, 3), dtype=bool)).any()
