"""배치 점수 지도. 칸마다 위협이 있을 만한 정도를 지형만 보고 계산한다.

상대 고도, 가시 범위, 엄폐, 숲 가장자리, 길목을 따로 계산해 두고 위협마다 다르게 섞는다.
가중치는 가정값이고 나중에 배그 킬 위치로 보정한다. 기본 에이전트는 이 지도를 모른다.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage

from ariadne_nav.core.board import Board, Terrain
from ariadne_nav.hazards.chokepoints import chokepoint_map
from ariadne_nav.sensing.los import Viewshed

# 가시 범위는 이 간격의 점에서만 재고 사이를 메운다
VIEW_STRIDE = 32


def _unit(a: np.ndarray) -> np.ndarray:
    low, high = float(a.min()), float(a.max())
    if high <= low:
        return np.zeros_like(a, dtype=np.float64)
    return (a.astype(np.float64) - low) / (high - low)


def _run_lengths(mask: np.ndarray) -> np.ndarray:
    """칸마다 그 칸이 속한 가로 연속 구간의 길이."""
    out = np.zeros(mask.shape, dtype=np.int64)
    for r, row in enumerate(mask.astype(np.int8)):
        edges = np.flatnonzero(np.diff(np.concatenate(([0], row, [0]))))
        for start, end in zip(edges[::2].tolist(), edges[1::2].tolist()):
            out[r, start:end] = end - start
    return out


class ScoreMaps:
    """특징 지도를 필요할 때 한 번만 계산한다."""

    def __init__(
        self,
        board: Board,
        cfg: dict[str, Any],
        focus: tuple[float, float],
        start_mask: np.ndarray,
        rng: np.random.Generator,
    ):
        self.board = board
        self.cfg = cfg
        self.focus = focus
        self.start_mask = start_mask
        self.rng = rng
        self._cache: dict[str, np.ndarray] = {}
        self.flow: tuple[np.ndarray, np.ndarray] | None = None

    def feature(self, name: str) -> np.ndarray:
        if name not in self._cache:
            self._cache[name] = getattr(self, f"_{name}")()
        return self._cache[name]

    def _high_ground(self) -> np.ndarray:
        """주변보다 얼마나 높은가."""
        sigma = 200.0 / self.board.cell_m
        height = self.board.height_m.astype(np.float64)
        return _unit(height - ndimage.gaussian_filter(height, sigma, mode="nearest"))

    def _open_view(self) -> np.ndarray:
        """얼마나 멀리 보이는가. 듬성듬성 재고 사이를 메운다."""
        board = self.board
        h, w = board.shape
        sight = self.cfg["sight"]
        shed = Viewshed(board, float(sight["terrain_sight_m"]), float(sight["eye_height_m"]), int(sight["forest_block_cells"]))
        rows = np.arange(VIEW_STRIDE // 2, h, VIEW_STRIDE)
        cols = np.arange(VIEW_STRIDE // 2, w, VIEW_STRIDE)
        grid = np.zeros((len(rows), len(cols)))
        for i, r in enumerate(rows.tolist()):
            for j, c in enumerate(cols.tolist()):
                grid[i, j] = float(shed.compute((r, c)).sum())
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
        coords = [(yy - rows[0]) / VIEW_STRIDE, (xx - cols[0]) / VIEW_STRIDE]
        return _unit(ndimage.map_coordinates(grid, coords, order=1, mode="nearest"))

    def _cover(self) -> np.ndarray:
        """옆과 위가 가려진 곳."""
        cover = 0.5 * (self.board.side_cover + self.board.top_cover)
        return _unit(ndimage.gaussian_filter(cover.astype(np.float64), 1.5, mode="nearest"))

    def _forest_edge(self) -> np.ndarray:
        """숲 가장자리. 밖을 보면서 숨을 수 있는 곳."""
        forest = self.board.terrain == int(Terrain.FOREST)
        edge = forest & ~ndimage.binary_erosion(forest, iterations=1)
        return _unit(ndimage.gaussian_filter(edge.astype(np.float64), 1.0, mode="nearest"))

    def _indoor(self) -> np.ndarray:
        """건물 안."""
        return (self.board.terrain == int(Terrain.FLOOR)).astype(np.float64)

    def _corner(self) -> np.ndarray:
        """건물 모퉁이 바깥. 벽과 대각선으로만 닿는 칸이라 양쪽 길을 모두 본다."""
        wall = self.board.terrain == int(Terrain.WALL)
        side = ndimage.binary_dilation(wall, ndimage.generate_binary_structure(2, 1))
        around = ndimage.binary_dilation(wall, np.ones((3, 3), dtype=bool))
        return (around & ~side & self.board.passable).astype(np.float64)

    def _room(self) -> np.ndarray:
        """건물의 방 안. 복도는 뺀다."""
        floor = self.board.terrain == int(Terrain.FLOOR)
        if self.board.floors is not None:
            floor &= ~self.board.floors.corridor
        return floor.astype(np.float64)

    def _corridor(self) -> np.ndarray:
        if self.board.floors is None:
            return np.zeros(self.board.shape)
        return self.board.floors.corridor.astype(np.float64)

    def _near_door(self) -> np.ndarray:
        """문 바로 안쪽과 바깥쪽 두 칸. 문 뒤에서 기다리는 자리다."""
        door = self.board.terrain == int(Terrain.DOOR)
        near = ndimage.binary_dilation(door, ndimage.generate_binary_structure(2, 1), iterations=2)
        return (near & ~door & self.board.passable).astype(np.float64)

    def _door(self) -> np.ndarray:
        """문."""
        return (self.board.terrain == int(Terrain.DOOR)).astype(np.float64)

    def _junction(self) -> np.ndarray:
        """골목 입구와 교차로. 문과 함께 시가지의 폭발물이 놓이는 곳이다."""
        terrain = self.board.terrain
        road = terrain == int(Terrain.ROAD)
        alley = terrain == int(Terrain.ALLEY)
        cross = ndimage.generate_binary_structure(2, 1)
        mouth = alley & ndimage.binary_dilation(road, cross)
        wide = self.board.cells_for(float(self.cfg["city"]["main_road_m"])) + 1
        crossing = (_run_lengths(road) > wide) & (_run_lengths(road.T).T > wide)
        return (mouth | crossing).astype(np.float64)

    def _choke(self) -> np.ndarray:
        """길이 몰리는 곳."""
        place = self.cfg.get("score_map") or {}
        score, flow_y, flow_x = chokepoint_map(
            self.board,
            self.start_mask,
            self.focus,
            int(place.get("samples", 60)),
            int(place.get("rounds", 3)),
            float(place.get("keep_out_m", 0.0)),
            self.rng,
        )
        self.flow = (flow_y, flow_x)
        return _unit(score)

    def mix(self, weights: dict[str, float]) -> np.ndarray:
        total = np.zeros(self.board.shape)
        for name, weight in weights.items():
            total += float(weight) * self.feature(name)
        total[~self.board.passable] = 0.0
        return total


def place_by_score(
    count: int,
    board: Board,
    placement: dict[str, Any],
    maps: ScoreMaps,
    rng: np.random.Generator,
) -> np.ndarray:
    """score_share는 점수 비례로, 나머지는 균일 무작위로 뽑는다. 같은 위협끼리 간격을 둔다."""
    h, w = board.shape
    score = maps.mix(placement["weights"])
    yy, xx = np.mgrid[0:h, 0:w]
    open_cells = board.passable.copy()
    keep_out = float(placement.get("keep_out_m", 0.0))
    if keep_out > 0.0:
        radius = keep_out / board.cell_m
        open_cells &= (yy - maps.focus[0]) ** 2 + (xx - maps.focus[1]) ** 2 > radius * radius
    away = float(placement.get("away_from_start_m", 0.0))
    if away > 0.0 and maps.start_mask is not None and maps.start_mask.any():
        # 출발 구역이 좁은 판(건물 출입문)은 출발지 가까이에 위협을 두지 않는다
        open_cells &= ndimage.distance_transform_edt(~maps.start_mask) * board.cell_m > away
    gap = board.cells_for(float(placement.get("min_gap_m", 0.0))) if placement.get("min_gap_m") else 0
    share = float(placement.get("score_share", 0.8))

    picked: list[tuple[int, int]] = []
    for _ in range(count):
        pool = np.flatnonzero(open_cells)
        if pool.size == 0:
            break
        weights = np.where(open_cells, score, 0.0).ravel()
        if rng.random() < share and weights.sum() > 0.0:
            flat = int(rng.choice(weights.size, p=weights / weights.sum()))
        else:
            flat = int(rng.choice(pool))
        r, c = np.unravel_index(flat, board.shape)
        picked.append((int(r), int(c)))
        if gap:
            open_cells &= (yy - r) ** 2 + (xx - c) ** 2 > gap * gap
        else:
            open_cells[r, c] = False
    if not picked:
        return np.zeros((0, 2), dtype=np.int64)
    return np.array(picked, dtype=np.int64)
