"""길찾기와 연결성. 합법 걸음 그래프(MoveGraph) 위에서 최소 비용 경로를 찾는다."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from ariadne_nav.core.moves import MoveGraph

Cell = tuple[int, int]


def plan_path(
    move_cost: np.ndarray,
    start: Cell,
    goal: Cell,
    risk: np.ndarray | None = None,
    risk_weight: float = 0.0,
    graph: MoveGraph | None = None,
) -> list[Cell]:
    """start 다음 칸부터 goal까지의 칸 목록. 길이 없으면 빈 목록."""
    if start == goal:
        return []
    if not np.isfinite(move_cost[goal]):
        return []
    cost = move_cost.astype(np.float64)
    if risk is not None and risk_weight > 0.0:
        cost = cost + risk_weight * risk
    return (graph or MoveGraph(cost)).path(cost, start, goal)


def largest_component(passable: np.ndarray) -> np.ndarray:
    """상하좌우로 이어진 가장 큰 통행 가능 영역."""
    labels, count = ndimage.label(passable)
    if count == 0:
        return np.zeros_like(passable, dtype=bool)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == int(sizes.argmax())
