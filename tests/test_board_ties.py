"""값이 같은 칸을 고르는 순서가 CPU에 따라 달라지면 같은 시드의 판이 컴퓨터마다 달라진다."""

import hashlib

import numpy as np
import pytest

from ariadne_nav.config import load_config
from ariadne_nav.core.world import World
from ariadne_nav.terrain.generator import smallest_cells


def test_ties_go_to_the_earlier_cell():
    values = np.array([3, 1, 1, 0, 1, 1, 2], dtype=np.float32)
    assert smallest_cells(values, 3).tolist() == [3, 1, 2]
    assert smallest_cells(values, 4).tolist() == [3, 1, 2, 4]


def test_no_tie_keeps_the_same_cells_as_before():
    values = np.random.default_rng(0).random(1000, dtype=np.float32)
    assert set(smallest_cells(values, 100)) == set(np.argpartition(values, 99)[:100])


# 물이나 숲의 경계에서 값이 겹치는 시드다. Windows와 Linux가 같은 판을 만드는지 여기서 잡는다.
TIED_BOARDS = {
    900117: "aedfcbc3ed61",
    900120: "a12042895501",
    900182: "0a7793bda939",
}


@pytest.mark.parametrize("seed", sorted(TIED_BOARDS))
def test_tied_board_is_the_same_on_every_computer(seed):
    terrain = World(load_config("retreat"), seed).board.terrain
    assert hashlib.md5(terrain.tobytes()).hexdigest()[:12] == TIED_BOARDS[seed]
