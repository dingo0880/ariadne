"""후보 중간목표. 축소 지도 위에서 뽑고, 공개 정보만 쓴다."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ariadne_nav.core.board import FloorPlan
from ariadne_nav.core.moves import MoveGraph
from ariadne_nav.core.world import PublicView
from ariadne_nav.env.observation import ReducedGrid


class CandidateGenerator(ABC):
    @abstractmethod
    def generate(self, view: PublicView) -> tuple[np.ndarray, np.ndarray]:
        """(K, 2) 칸 번호와 고를 수 있는지 나타내는 (K,) 마스크를 돌려준다."""


class SpacedCandidates(CandidateGenerator):
    """다음 안전구역 안에서 서로 멀리 떨어진 칸들을 고른다."""

    def __init__(self, reachable: np.ndarray, grid: ReducedGrid, k: int, risk_threshold: float):
        self.grid = grid
        self.reachable = reachable
        self.k = k
        self.risk_threshold = risk_threshold
        self.rep, self.has_rep = self._representatives(reachable)
        self.filter_fallbacks = 0
        # 위험 필터를 걸기 전의 후보. 필터 점검에 쓴다.
        self.last_valid = np.zeros(k, dtype=bool)

    def _representatives(self, reachable: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """축소 칸마다 가운데에 가장 가까운 통행 가능 칸을 대표로 정한다."""
        g = self.grid
        b = g.block
        size = g.size
        rep = np.zeros((size, size, 2), dtype=np.int32)
        has = np.zeros((size, size), dtype=bool)

        filled = np.zeros((g.ph, g.pw), dtype=bool)
        filled[: reachable.shape[0], : reachable.shape[1]] = reachable
        n_r, n_c = g.ph // b, g.pw // b
        blocks = filled.reshape(n_r, b, n_c, b).transpose(0, 2, 1, 3).reshape(n_r, n_c, b * b)

        centre = (b - 1) / 2.0
        yy, xx = np.mgrid[0:b, 0:b]
        closeness = -np.hypot(yy - centre, xx - centre).ravel()
        score = np.where(blocks, closeness + b * 4.0, -np.inf)
        best = score.argmax(axis=2)
        offset_r, offset_c = np.unravel_index(best, (b, b))
        rows, cols = np.mgrid[0:n_r, 0:n_c]
        rep[:n_r, :n_c, 0] = rows * b + offset_r
        rep[:n_r, :n_c, 1] = cols * b + offset_c
        has[:n_r, :n_c] = blocks.any(axis=2)
        return rep, has

    def _region(self, view: PublicView) -> tuple[np.ndarray, np.ndarray]:
        """고를 수 있는 축소 칸과 그 안에서 실제로 쓸 수 있는 칸."""
        for mask in (view.safe_next, view.safe_now):
            allowed = mask & self.reachable
            region = self.grid.pool(allowed, False, 0.0) > 0.0
            if region.any():
                return region, allowed
        return self.has_rep, self.reachable

    def _cell_in(self, block: np.ndarray, allowed: np.ndarray) -> tuple[int, int]:
        """축소 칸 안에서 쓸 수 있는 칸 중 가운데에 가장 가까운 칸."""
        r, c = self.rep[block[0], block[1]]
        if self.has_rep[block[0], block[1]] and allowed[r, c]:
            return int(r), int(c)
        size = self.grid.block
        top, left = int(block[0]) * size, int(block[1]) * size
        rows, cols = np.nonzero(allowed[top : top + size, left : left + size])
        centre = (size - 1) / 2.0
        best = int(np.hypot(rows - centre, cols - centre).argmin())
        return top + int(rows[best]), left + int(cols[best])

    def generate(self, view: PublicView) -> tuple[np.ndarray, np.ndarray]:
        region, allowed = self._region(view)
        pts = np.argwhere(region)
        me = np.array(self.grid.to_reduced(view.pos))

        order = [int(((pts - me) ** 2).sum(axis=1).argmin())]
        nearest = ((pts - pts[order[0]]) ** 2).sum(axis=1)
        while len(order) < self.k:
            far = int(nearest.argmax())
            if nearest[far] == 0:
                break
            order.append(far)
            nearest = np.minimum(nearest, ((pts - pts[far]) ** 2).sum(axis=1))

        chosen = pts[order]
        cells = np.tile(np.array(view.pos, dtype=np.int32), (self.k, 1))
        for i, block in enumerate(chosen):
            cells[i] = self._cell_in(block, allowed)
        valid = np.zeros(self.k, dtype=bool)
        valid[: len(order)] = True
        if view.goal is not None:
            cells[0] = view.goal
            valid[0] = True

        self.last_valid = valid.copy()
        risk = view.risk_map()[cells[:, 0], cells[:, 1]]
        safe = valid & (risk < self.risk_threshold)
        if safe.any():
            return cells, safe
        # 전부 걸러지면 가장 덜 위험한 후보 하나만 남긴다
        self.filter_fallbacks += 1
        only = np.zeros(self.k, dtype=bool)
        only[int(np.where(valid, risk, np.inf).argmin())] = True
        return cells, only


class ForwardCandidates(SpacedCandidates):
    """목표형 판의 후보. 내 주변에서 목표까지 더 가까워지는 칸들을 고른다.

    첫 후보는 항상 목표다. 목표까지의 거리는 지형만으로 재므로 공개 정보다. 엄폐물에서
    엄폐물로 이어지는 사슬은 이 후보들을 어떻게 잇느냐로 나타난다.
    """

    def __init__(
        self,
        reachable: np.ndarray,
        grid: ReducedGrid,
        k: int,
        risk_threshold: float,
        move_cost: np.ndarray,
        goal: tuple[int, int],
        reach_cells: int,
        graph: MoveGraph,
        floors: FloorPlan | None = None,
        cell_m: float = 1.0,
    ):
        super().__init__(reachable, grid, k, risk_threshold)
        self.reach = reach_cells
        self.floors = floors
        self.cell_m = cell_m
        self.goal = goal
        self.graph = graph
        self.open_reachable = reachable
        self.blocked_seen = 0
        self._measure(move_cost)

    def _measure(self, move_cost: np.ndarray) -> None:
        self.to_goal = self.graph.times(move_cost, self.goal, reverse=True)
        rep_r, rep_c = self.rep[..., 0], self.rep[..., 1]
        self.rep_to_goal = np.where(self.has_rep, self.to_goal[rep_r, rep_c], np.inf)
        # 앞을 내다보는 비교 기준이 쓰는 칸들. 축소 칸마다 대표 하나다.
        self.nodes = self.rep[self.has_rep].copy()

    def refresh(self, move_cost: np.ndarray, blocked: np.ndarray) -> None:
        """새로 확인한 막힌 칸을 지도에 넣는다. 에이전트가 아는 것만 받는다."""
        count = int(blocked.sum())
        if count == self.blocked_seen:
            return
        self.blocked_seen = count
        self.reachable = self.open_reachable & ~blocked
        self.rep, self.has_rep = self._representatives(self.reachable)
        self._measure(move_cost)

    def _gap(self, rows: np.ndarray, cols: np.ndarray, pos: tuple[int, int]) -> np.ndarray:
        """칸 사이 거리. 건물은 층을 옆으로 이어 붙였으므로 층 안 거리와 층 높이로 잰다."""
        if self.floors is None:
            return np.hypot(rows - pos[0], cols - pos[1])
        plan = self.floors
        level, r, c = plan.local(rows, cols)
        here, hr, hc = plan.local(np.array(pos[0]), np.array(pos[1]))
        rise = (level - here) * plan.floor_height_m / self.cell_m
        return np.sqrt((r - hr) ** 2 + (c - hc) ** 2 + rise**2)

    def _region(self, view: PublicView) -> tuple[np.ndarray, np.ndarray]:
        gap = self._gap(self.rep[..., 0], self.rep[..., 1], view.pos)
        near = self.has_rep & (gap <= self.reach)
        forward = near & (self.rep_to_goal < self.to_goal[view.pos])
        if forward.any():
            return forward, self.reachable
        return (near if near.any() else self.has_rep), self.reachable
