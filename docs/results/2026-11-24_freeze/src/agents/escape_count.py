"""EscapeCount(k). 그리로 갔을 때 다음 선택지가 몇 개 남는지 센다.

에이전트가 아는 정보(믿음 지도, 공개된 안전구역, 지형)만 쓴다. 추정 위험이 기준 이상인
칸은 지나가지 않는 안전한 길만 인정한다. 후보 사이를 hop_ticks 안에 갈 수 있으면 한
단계로 친다. k=1은 한 단계, k=2는 두 단계 안에 닿는 서로 다른 후보 수를 센다.

목표형 판에는 지금 후보들 사이의 거리가 뜻이 없다. 후보가 전부 내 주변이기 때문이다.
그래서 그 후보에 도착했을 때 생길 다음 후보를 센다. 축소 칸의 대표 칸 중에서 그 후보보다
목표에 가깝고 안전한 길로 hop_ticks 안에 닿는 칸이 다음 후보다.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ariadne_nav.agents.travel import travel_times
from ariadne_nav.core.moves import MoveGraph


class EscapeCount:
    """forward_share가 있으면 v2다. 목표형 판에서 충분히 나아가는 후보만 놓고 비교한다."""

    def __init__(self, cfg: dict[str, Any], k: int, forward_share: float | None = None):
        if k not in (1, 2):
            raise ValueError("k는 1 또는 2다")
        self.k = k
        self.forward_share = forward_share
        self.threshold = float(cfg["action"]["risk_filter_threshold"])
        self.hop_ticks = float(cfg["escape"]["hop_ticks"])
        self.risk_weight = float(cfg["pathing"]["risk_weight"])

    def counts(self, info: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """후보별 (남는 선택지 수, 안전한 길로 도착하는 시간, 후보 번호)."""
        view = info["view"]
        allowed = np.flatnonzero(info["action_mask"])
        cells = info["candidates"][allowed]
        risk = view.risk_map()
        safe_cost = np.where(risk < self.threshold, info["move_cost"], np.inf)
        safe_cost[view.pos] = info["move_cost"][view.pos]

        rr, cc = cells[:, 0], cells[:, 1]
        graph = info.get("graph") or MoveGraph(info["move_cost"])
        arrive = travel_times(safe_cost, view.pos, graph)[rr, cc]

        size = allowed.size
        hop = np.zeros((size, size), dtype=bool)
        seen: dict[tuple[int, int], np.ndarray] = {}
        for i, cell in enumerate(map(tuple, cells.tolist())):
            if not np.isfinite(safe_cost[cell]):
                continue
            if cell not in seen:
                seen[cell] = graph.times(safe_cost, cell)[rr, cc]
            hop[i] = seen[cell] <= self.hop_ticks
        np.fill_diagonal(hop, False)

        reach = hop
        if self.k == 2:
            reach = hop | (hop.astype(np.int32) @ hop.astype(np.int32) > 0)
            np.fill_diagonal(reach, False)
        return reach.sum(axis=1), arrive, allowed

    def goal_counts(self, info: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """목표형 판의 후보별 (다음 후보 수, 안전한 길로 도착하는 시간, 후보 번호)."""
        view = info["view"]
        allowed = np.flatnonzero(info["action_mask"])
        cells = info["candidates"][allowed]
        nodes, to_goal = info["nodes"], info["to_goal"]
        node_r, node_c = nodes[:, 0], nodes[:, 1]
        node_goal = to_goal[node_r, node_c]

        risk = view.risk_map()
        safe_cost = np.where(risk < self.threshold, info["move_cost"], np.inf)
        safe_cost[view.pos] = info["move_cost"][view.pos]
        graph = info.get("graph") or MoveGraph(info["move_cost"])
        arrive = travel_times(safe_cost, view.pos, graph)[cells[:, 0], cells[:, 1]]

        counts = np.zeros(allowed.size, dtype=np.int64)
        for i, cell in enumerate(map(tuple, cells.tolist())):
            if not np.isfinite(safe_cost[cell]):
                continue
            if cell == view.goal:
                counts[i] = len(nodes) if arrive[i] <= self.hop_ticks else -1
                continue
            ahead = node_goal < to_goal[cell]
            found = self._within_hop(graph, safe_cost, cell, node_r, node_c) & ahead
            if self.k == 2 and found.any():
                starts = [tuple(p) for p in nodes[found].tolist()]
                found |= self._within_hop(graph, safe_cost, starts, node_r, node_c) & ahead
            counts[i] = int(found.sum())
        return counts, arrive, allowed

    def _within_hop(self, graph: MoveGraph, cost: np.ndarray, starts, node_r: np.ndarray, node_c: np.ndarray) -> np.ndarray:
        """starts 중 어디서든 hop_ticks 안에 닿는 칸들."""
        times = graph.times(cost, starts, limit=self.hop_ticks)
        return times[node_r, node_c] <= self.hop_ticks

    def _act_goal(self, info: dict[str, Any]) -> int:
        counts, arrive, allowed = self.goal_counts(info)
        view = info["view"]
        graph = info.get("graph")
        cells = info["candidates"][allowed]
        rr, cc = cells[:, 0], cells[:, 1]
        left = info["to_goal"][rr, cc]
        late = arrive + left > view.deadline_ticks
        if late.all():
            # 안전한 길로는 늦으면 위험을 감수하고 목표까지 가장 빠른 후보로 간다
            times = travel_times(info["move_cost"] + self.risk_weight * view.risk_map(), view.pos, graph)
            return int(allowed[(times[rr, cc] + left).argmin()])
        risk = view.risk_map()[rr, cc]
        score = np.where(late, -2, counts)
        if self.forward_share is not None:
            score = np.where(self._forward_enough(info, cells, late), score, -3)
        best = np.lexsort((left, risk, -score))[0]
        return int(allowed[best])

    def _forward_enough(self, info: dict[str, Any], cells: np.ndarray, late: np.ndarray) -> np.ndarray:
        """제때 닿는 후보 중 가장 많이 나아가는 후보의 forward_share 이상 나아가는 후보."""
        view = info["view"]
        to_goal = info["to_goal"]
        gain = to_goal[view.pos] - to_goal[cells[:, 0], cells[:, 1]]
        ring = ~late & ~np.all(cells == np.array(view.goal), axis=1)
        if not ring.any():
            return np.ones(len(cells), dtype=bool)
        return gain >= self.forward_share * float(gain[ring].max())

    def act(self, obs: dict[str, np.ndarray], info: dict[str, Any]) -> int:
        if "nodes" in info:
            return self._act_goal(info)
        counts, arrive, allowed = self.counts(info)
        view = info["view"]
        cells = info["candidates"][allowed]
        late = arrive > view.deadline_ticks
        if late.all():
            # 안전한 길로 제때 닿는 후보가 없으면 위험을 감수하고 가장 빨리 닿는 곳으로 간다
            times = travel_times(info["move_cost"] + self.risk_weight * view.risk_map(), view.pos, info.get("graph"))
            return int(allowed[times[cells[:, 0], cells[:, 1]].argmin()])
        risk = view.risk_map()[cells[:, 0], cells[:, 1]]
        score = np.where(late, -1, counts)
        best = np.lexsort((arrive, risk, -score))[0]
        return int(allowed[best])
