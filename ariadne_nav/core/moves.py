"""합법 걸음의 그래프. 길찾기, 시간 계산, 길목 지도가 모두 이것 하나를 쓴다.

걸음 비용은 들어가는 칸의 값이고 대각선은 √2배다. 벽이나 물 모서리를 스치는 대각선과
경사 상한을 넘는 걸음은 그래프에 없다. World와 신이 쓰는 규칙과 같다.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

from ariadne_nav.core.board import DIRS, SQRT2, TICK_STEPS

Cell = tuple[int, int]
# 이 값보다 먼 칸은 없는 것으로 친다. 위험을 더한 비용도 이보다 훨씬 작다.
FAR = 1e12


class MoveGraph:
    """칸 사이 합법 걸음. 구조는 판마다 한 번 만들고 비용만 바꿔 쓴다."""

    def __init__(self, cost: np.ndarray, blocked: np.ndarray | None = None, links: np.ndarray | None = None):
        h, w = cost.shape
        self.shape = (h, w)
        self.width = w
        self.n = h * w
        passable = np.isfinite(cost)
        index = np.arange(self.n).reshape(h, w)
        sources, targets, scales = [], [], []
        for i, (dr, dc) in enumerate(DIRS):
            src_r = slice(max(0, -dr), h - max(0, dr))
            src_c = slice(max(0, -dc), w - max(0, dc))
            dst_r = slice(max(0, dr), h - max(0, -dr))
            dst_c = slice(max(0, dc), w - max(0, -dc))
            ok = passable[src_r, src_c] & passable[dst_r, dst_c]
            if dr and dc:
                ok &= passable[dst_r, src_c] & passable[src_r, dst_c]
            if blocked is not None:
                ok &= ~blocked[i][src_r, src_c]
            sources.append(index[src_r, src_c][ok])
            targets.append(index[dst_r, dst_c][ok])
            scales.append(np.full(int(ok.sum()), SQRT2 if dr and dc else 1.0))
        if links is not None and len(links):
            # 계단은 양쪽으로 오간다. 걸음 비용은 다른 걸음처럼 들어가는 칸의 값이다.
            low, high = links[:, 0].astype(np.int64), links[:, 1].astype(np.int64)
            open_both = passable.ravel()[low] & passable.ravel()[high]
            low, high = low[open_both], high[open_both]
            sources += [low, high]
            targets += [high, low]
            scales += [np.ones(low.size), np.ones(low.size)]
        source = np.concatenate(sources)
        target = np.concatenate(targets)
        scale = np.concatenate(scales)
        order = np.lexsort((target, source))
        self.source = source[order]
        self.target = target[order]
        self.scale = scale[order]
        self.indptr = np.searchsorted(self.source, np.arange(self.n + 1))
        self.reverse_perm = np.lexsort((self.source, self.target))
        self.reverse_indptr = np.searchsorted(self.target[self.reverse_perm], np.arange(self.n + 1))

    def _weights(self, cost: np.ndarray) -> np.ndarray:
        """비용 지도를 걸음별 틱으로 바꾼다. World가 쓰는 step_need와 같은 반올림이다."""
        flat = cost.ravel().astype(np.float64)
        weight = np.maximum(np.rint(flat[self.target] * self.scale * TICK_STEPS), 1.0) / TICK_STEPS
        return np.where(np.isfinite(weight), weight, FAR)

    def _matrix(self, weight: np.ndarray, reverse: bool) -> csr_matrix:
        if reverse:
            perm = self.reverse_perm
            return csr_matrix((weight[perm], self.source[perm], self.reverse_indptr), shape=(self.n, self.n))
        return csr_matrix((weight, self.target, self.indptr), shape=(self.n, self.n))

    def _index(self, cell: Cell) -> int:
        return cell[0] * self.width + cell[1]

    def search(
        self,
        cost: np.ndarray,
        starts: Cell | list[Cell],
        limit: float | None = None,
        reverse: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """starts에서 모든 칸까지의 시간과 이전 칸 번호. 여러 곳에서 시작할 수 있다.

        reverse면 시간이 "그 칸에서 starts까지"이고 이전 칸은 starts 쪽 다음 칸이다.
        """
        cells = [starts] if isinstance(starts, tuple) else starts
        indices = [self._index(cell) for cell in cells]
        matrix = self._matrix(self._weights(cost), reverse)
        bound = FAR / 2.0 if limit is None else limit
        if len(indices) == 1:
            dist, pred = dijkstra(matrix, directed=True, indices=indices[0], return_predecessors=True, limit=bound)
        else:
            dist, pred, _ = dijkstra(matrix, directed=True, indices=indices, return_predecessors=True, limit=bound, min_only=True)
        return dist.reshape(self.shape), pred

    def times(
        self,
        cost: np.ndarray,
        starts: Cell | list[Cell],
        limit: float | None = None,
        reverse: bool = False,
    ) -> np.ndarray:
        """실제로 걸리는 틱. 소수 여유가 이월되므로 걸음 합을 올림한 값이다."""
        return np.ceil(self.search(cost, starts, limit, reverse)[0])

    def path(self, cost: np.ndarray, start: Cell, goal: Cell) -> list[Cell]:
        """start 다음 칸부터 goal까지. 길이 없으면 빈 목록."""
        if start == goal:
            return []
        dist, pred = self.search(cost, start)
        if not np.isfinite(dist[goal]):
            return []
        at = self._index(goal)
        here = self._index(start)
        cells: list[Cell] = []
        while at != here:
            cells.append(divmod(int(at), self.width))
            at = int(pred[at])
        cells.reverse()
        return cells

    def walk_back(self, pred: np.ndarray, start: Cell) -> np.ndarray:
        """reverse 탐색의 이전 칸 표를 따라 start에서 목표까지 간 칸들."""
        at = self._index(start)
        cells = [at]
        while True:
            at = int(pred[at])
            if at < 0:
                break
            cells.append(at)
        rows, cols = np.divmod(np.array(cells), self.width)
        return np.stack([rows, cols], axis=1)

    def largest_region(self, passable: np.ndarray) -> np.ndarray:
        """합법 걸음으로 서로 오갈 수 있는 가장 큰 영역."""
        keep = passable.ravel()
        if not keep.any():
            return np.zeros_like(passable, dtype=bool)
        data = np.ones(self.source.size, dtype=np.int8)
        matrix = csr_matrix((data, self.target, self.indptr), shape=(self.n, self.n))
        _, labels = connected_components(matrix, directed=True, connection="strong")
        sizes = np.bincount(labels[keep])
        return (labels == int(sizes.argmax())).reshape(passable.shape) & passable
