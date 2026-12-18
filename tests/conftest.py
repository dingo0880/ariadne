from __future__ import annotations

import numpy as np
import pytest

from ariadne_nav.config import load_config
from ariadne_nav.core.board import Board, Terrain
from ariadne_nav.terrain.costs import cover_maps, move_cost_map


@pytest.fixture
def cfg():
    return load_config("step1_demo")


def make_board(cfg, terrain, height=None, cell_m=10.0) -> Board:
    """테스트용 판을 직접 만든다."""
    terrain = np.asarray(terrain, dtype=np.int8)
    height = np.zeros(terrain.shape, dtype=np.float32) if height is None else np.asarray(height, dtype=np.float32)
    side, top = cover_maps(terrain, cfg)
    return Board(
        cell_m=cell_m,
        height_m=height,
        building_height_m=np.zeros(terrain.shape, dtype=np.float32),
        terrain=terrain,
        move_cost=move_cost_map(terrain, height, cell_m, cfg),
        side_cover=side,
        top_cover=top,
    )


def grass(n: int, m: int | None = None) -> np.ndarray:
    return np.full((n, m or n), int(Terrain.GRASS), dtype=np.int8)


@pytest.fixture
def cfg_board_open_forest(cfg):
    """왼쪽은 풀밭, 오른쪽은 숲."""
    terrain = np.full((20, 20), int(Terrain.GRASS), dtype=np.int8)
    terrain[:, 10:] = int(Terrain.FOREST)
    return make_board(cfg, terrain)


@pytest.fixture
def wall_board(cfg):
    """가운데에 세로 벽이 있는 판."""
    terrain = np.full((20, 20), int(Terrain.GRASS), dtype=np.int8)
    terrain[:, 10] = int(Terrain.WALL)
    return make_board(cfg, terrain)
