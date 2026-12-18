"""가시선과 시야.

칸마다 두 칸 사이 선을 그려 판정한다. 선은 항상 같은 쪽에서 그리므로 시야는 대칭이다.
선이 지나는 칸의 표는 반경별로 한 번만 만들고, 파이썬 반복문 없이 numpy로 처리한다.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from ariadne_nav.core.board import Board, Terrain

Cell = tuple[int, int]


@lru_cache(maxsize=32)
def _sight_table(radius: int) -> tuple[np.ndarray, ...]:
    """반경 안의 칸마다 시선이 지나는 칸들. line_of_sight와 같은 칸을 지난다.

    두 칸 사이 선은 언제나 번호가 작은 쪽(p)에서 큰 쪽(q)으로 그린다. 그래서 어느 쪽에서
    보든 같은 칸을 지나고, 시야는 대칭이다.
    """
    r = radius
    reach = np.arange(-r, r + 1)
    dy, dx = np.meshgrid(reach, reach, indexing="ij")
    keep = (dy**2 + dx**2 <= r * r) & ((dy != 0) | (dx != 0))
    ey, ex = dy[keep].astype(np.int64), dx[keep].astype(np.int64)
    n = np.maximum(np.abs(ey), np.abs(ex))
    forward = (ey > 0) | ((ey == 0) & (ex > 0))

    k = np.arange(r + 1, dtype=np.int64)[None, :]
    span = n[:, None]
    valid = k <= span
    j = np.where(forward[:, None], k, span - k)
    start_y = np.where(forward, 0, ey)[:, None]
    start_x = np.where(forward, 0, ex)[:, None]
    run_y = np.where(forward, ey, -ey)[:, None]
    run_x = np.where(forward, ex, -ex)[:, None]
    sy = start_y + (2 * j * run_y + span) // (2 * span)
    sx = start_x + (2 * j * run_x + span) // (2 * span)
    sy = np.where(valid, sy, 0)
    sx = np.where(valid, sx, 0)
    middle = (k >= 1) & (k < span)
    steps = (k >= 0) & (k < span)
    fraction = np.where(valid, j / span, 0.0)
    return ey, ex, forward, sy, sx, middle, steps, fraction


class Viewshed:
    """한 판의 시야 계산기. 지형이 바뀌지 않으므로 판마다 하나만 만든다.

    칸마다 line_of_sight와 같은 규칙으로 판정한다. 관측자 주변의 칸을 한꺼번에 계산한다.

    from_roof면 관측자가 그 칸의 옥상에 있다. 벽은 높이로만 판정하고, 지붕 아래 칸은 보지
    못한다. 옥상의 관측자는 땅 위 사람과 시야가 같지 않으므로 대칭 규칙의 예외다.
    """

    def __init__(
        self,
        board: Board,
        sight_m: float,
        eye_height_m: float,
        forest_block_cells: int,
        from_roof: bool = False,
    ):
        self.shape = board.shape
        self.radius = board.cells_for(sight_m)
        self.eye = float(eye_height_m)
        self.forest_block = int(forest_block_cells)
        self.height = board.sight_height_m.astype(np.float64)
        self.ground = board.height_m.astype(np.float64)
        self.opaque = board.side_cover >= 1.0
        self.forest = board.terrain == int(Terrain.FOREST)
        self.any_opaque = bool(self.opaque.any())
        self.any_forest = bool(self.forest.any())
        self.from_roof = from_roof
        self.open_sky = board.top_cover < 1.0
        # 낮은 가구와 창문. 너머가 보이지만 그 뒤에 있으면 몸이 가려진다
        self.low = np.isin(board.terrain, (int(Terrain.LOW_FURNITURE), int(Terrain.WINDOW)))
        self.any_low = bool(self.low.any())

    def compute(self, cell: Cell) -> np.ndarray:
        return self.compute_split(cell)[0]

    def compute_split(self, cell: Cell) -> tuple[np.ndarray, np.ndarray]:
        """(보이는 칸, 그중 낮은 가구나 창문 너머라 몸이 가려진 칸)."""
        h, w = self.shape
        r0, c0 = cell
        ey, ex, forward, sy, sx, middle, steps, fraction = _sight_table(self.radius)
        end_r, end_c = r0 + ey, c0 + ex
        inside = np.flatnonzero((end_r >= 0) & (end_r < h) & (end_c >= 0) & (end_c < w))
        end_r, end_c = end_r[inside], end_c[inside]
        rr, cc = r0 + sy[inside], c0 + sx[inside]
        mid = middle[inside]

        here = (self.height if self.from_roof else self.ground)[r0, c0] + self.eye
        there = self.ground[end_r, end_c] + self.eye
        near = np.where(forward[inside], here, there)[:, None]
        far = np.where(forward[inside], there, here)[:, None]
        line = near + (far - near) * fraction[inside]
        visible = ~((self.height[rr, cc] > line) & mid).any(axis=1)

        if self.any_forest:
            visible &= (self.forest[rr, cc] & mid).sum(axis=1) < self.forest_block
        if self.from_roof:
            visible &= self.open_sky[end_r, end_c]
        elif self.any_opaque:
            visible &= ~(self.opaque[rr, cc] & mid).any(axis=1)
            # 벽 두 개가 대각선으로 맞닿은 틈은 지나가지 못한다
            step = steps[inside][:, :-1]
            r_a, r_b, c_a, c_b = rr[:, :-1], rr[:, 1:], cc[:, :-1], cc[:, 1:]
            gap = self.opaque[r_a, c_b] & self.opaque[r_b, c_a] & (r_a != r_b) & (c_a != c_b) & step
            visible &= ~gap.any(axis=1)

        out = np.zeros(self.shape, dtype=bool)
        out[end_r[visible], end_c[visible]] = True
        out[r0, c0] = True
        shielded = np.zeros(self.shape, dtype=bool)
        if self.any_low:
            behind = visible & (self.low[rr, cc] & mid).any(axis=1)
            shielded[end_r[behind], end_c[behind]] = True
        return out, shielded


def line_of_sight(board: Board, a: Cell, b: Cell, eye_height_m: float, forest_block_cells: int) -> bool:
    """두 칸 사이 가시선. 양 끝을 정렬해 계산하므로 a→b와 b→a가 항상 같다."""
    if a == b:
        return True
    p, q = (a, b) if a <= b else (b, a)
    n = max(abs(q[0] - p[0]), abs(q[1] - p[1]))
    j = np.arange(0, n + 1, dtype=np.int64)
    rr = p[0] + (2 * j * (q[0] - p[0]) + n) // (2 * n)
    cc = p[1] + (2 * j * (q[1] - p[1]) + n) // (2 * n)

    opaque = board.side_cover >= 1.0
    if opaque[rr[1:-1], cc[1:-1]].any():
        return False
    diagonal = (rr[:-1] != rr[1:]) & (cc[:-1] != cc[1:])
    if (opaque[rr[:-1], cc[1:]] & opaque[rr[1:], cc[:-1]] & diagonal).any():
        return False
    forest = board.terrain == int(Terrain.FOREST)
    if int(forest[rr[1:-1], cc[1:-1]].sum()) >= forest_block_cells:
        return False

    height = board.sight_height_m.astype(np.float64)
    ground = board.height_m.astype(np.float64)
    start = ground[p] + eye_height_m
    end = ground[q] + eye_height_m
    line = start + (end - start) * (j / n)
    return bool((height[rr[1:-1], cc[1:-1]] <= line[1:-1]).all())


def disc_cells(shape: tuple[int, int], cell: Cell, radius: int) -> tuple[np.ndarray, np.ndarray]:
    """cell 중심 반경 radius 칸 안의 칸 번호. 반경 1이면 대각선까지 맞닿은 8칸이다."""
    h, w = shape
    r0, c0 = cell
    rows = np.arange(max(0, r0 - radius), min(h, r0 + radius + 1))
    cols = np.arange(max(0, c0 - radius), min(w, c0 + radius + 1))
    rr, cc = np.meshgrid(rows, cols, indexing="ij")
    keep = (rr - r0) ** 2 + (cc - c0) ** 2 <= (radius + 0.5) ** 2
    return rr[keep], cc[keep]
