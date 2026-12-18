"""판 구조. 모든 레이어는 (H, W) 배열이다."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np

Cell = tuple[int, int]
SQRT2 = float(np.sqrt(2.0))
# 여덟 방향. 칸 사이 걸음은 어디서나 이 순서로 다룬다.
DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
# 이동 여유의 단위. 걸음 비용을 1/4틱으로 맞춰서 신이 상태를 정확히 셀 수 있게 한다.
TICK_STEPS = 4


def step_need(cost, diagonal: bool = False):
    """이 칸으로 한 걸음 들어가는 데 드는 틱. World, 신, 길찾기가 모두 이 값을 쓴다."""
    scale = SQRT2 if diagonal else 1.0
    return np.maximum(np.rint(cost * scale * TICK_STEPS), 1.0) / TICK_STEPS


class Terrain(IntEnum):
    GRASS = 0
    ROAD = 1
    FOREST = 2
    WATER = 3
    FLOOR = 4
    WALL = 5
    DOOR = 6
    STAIRS = 7
    ALLEY = 8
    LOW_FURNITURE = 9
    TALL_FURNITURE = 10
    WINDOW = 11
    VOID = 12


TERRAIN_KEYS: dict[Terrain, str] = {
    Terrain.GRASS: "grass",
    Terrain.ROAD: "road",
    Terrain.FOREST: "forest",
    Terrain.WATER: "water",
    Terrain.FLOOR: "floor",
    Terrain.WALL: "wall",
    Terrain.DOOR: "door",
    Terrain.STAIRS: "stairs",
    Terrain.ALLEY: "alley",
    Terrain.LOW_FURNITURE: "low_furniture",
    Terrain.TALL_FURNITURE: "tall_furniture",
    Terrain.WINDOW: "window",
    Terrain.VOID: "void",
}


@dataclass
class Board:
    cell_m: float
    height_m: np.ndarray
    building_height_m: np.ndarray
    terrain: np.ndarray
    move_cost: np.ndarray
    side_cover: np.ndarray
    top_cover: np.ndarray
    floors: "FloorPlan | None" = None
    # (방향, 행, 열). 칸 사이 고도차가 경사 상한을 넘어 막힌 걸음
    blocked_steps: np.ndarray | None = None

    @property
    def links(self) -> np.ndarray | None:
        """칸끼리 이웃이 아닌데 걸어서 오갈 수 있는 짝 (아래층 칸 번호, 위층 칸 번호). 계단이다."""
        return None if self.floors is None else self.floors.links

    @property
    def shape(self) -> tuple[int, int]:
        return self.height_m.shape  # type: ignore[return-value]

    @property
    def sight_height_m(self) -> np.ndarray:
        """가시선 높이 = 지형 고도 + 건물 높이."""
        return self.height_m + self.building_height_m

    @property
    def passable(self) -> np.ndarray:
        return np.isfinite(self.move_cost)

    def cells_for(self, metres: float) -> int:
        """거리(m)를 칸 수로 바꾼다. 최소 1칸."""
        return max(1, int(round(metres / self.cell_m)))


@dataclass
class FloorPlan:
    """층 여러 개를 옆으로 이어 붙인 판의 구조.

    층마다 rows × width 칸이고, 층 사이에는 벽 한 줄이 있다. 그래서 k층의 (r, c)는 판의
    (r, c + k × stride)다. 계단은 모든 층의 같은 자리에 있고, 위아래 층의 같은 칸끼리 이어진다.
    """

    count: int
    rows: int
    width: int
    stride: int
    # 칸마다 몇 층인지. 층 사이의 벽은 -1이다
    floor_of: np.ndarray
    corridor: np.ndarray
    # 바깥으로 나가는 문 (1층)
    exits: list[tuple[int, int]] = field(default_factory=list)
    links: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), dtype=np.int64))
    floor_height_m: float = 3.0
    # 방 번호 (층마다 1부터). 복도와 벽은 0이다. 그림과 가구 배치에 쓴다
    rooms: np.ndarray | None = None
    # 1층 바깥 마당
    yard: np.ndarray | None = None

    def floor(self, cell: tuple[int, int]) -> int:
        return int(self.floor_of[cell])

    def local(self, rows: np.ndarray, cols: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """판의 칸을 (층, 층 안의 행, 층 안의 열)로 바꾼다."""
        level = cols // self.stride
        return level, rows, cols - level * self.stride
