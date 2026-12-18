"""공개 정보로 걸리는 시간을 잰다. 실제 이동과 같은 걸음 규칙을 쓴다."""

from __future__ import annotations

import numpy as np

from ariadne_nav.core.moves import MoveGraph


def travel_times(cost: np.ndarray, start: tuple[int, int], graph: MoveGraph | None = None) -> np.ndarray:
    """start에서 모든 칸까지 걸리는 틱. 못 가는 칸은 inf."""
    return (graph or MoveGraph(cost)).times(cost, start)
