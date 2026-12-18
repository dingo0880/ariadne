"""EscapeCount v3 (11/23, 목표형 판, k=1). 기존 EscapeCount·v2는 그대로 두고 새로 만든다.

v2는 다음 후보를 "안전(위험 < 기준)이면 1개"로 센다. v3는 개수 대신 "살아남는 다음 선택지의
기대 개수"를 센다.

  점수 = exp(-후보까지 손실) × Σ_다음 후보 exp(-후보에서 그 칸까지 최소 손실)

- 손실은 가능성 규칙과 같은 칸 손실 -log(1 - r)이다.
- 후보까지 손실은 World가 실제로 걷는 길 위의 합이다 (가능성 규칙의 d0과 같음).
- 다음 후보: 축소 칸의 대표 칸 중 그 후보보다 목표에 가깝고, 이동 비용 기준 hop_ticks 안에 닿는 칸.
  v2는 안전한 칸만 지나는 길로 쟀지만, v3는 위험을 가중치로 반영하므로 위험한 칸도 지나갈 수 있다.
- 후보에서 다음 칸까지 손실은 이동 비용 기준 가장 빠른 길 위의 합이다 (hop_ticks 안만 탐색해서 빠르다).
- 나머지(늦는 후보, 전진 필터 forward_share, 동점 처리)는 v2와 같다.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ariadne_nav.agents.chain_survival import ChainSurvival, cell_loss
from ariadne_nav.agents.escape_count import EscapeCount
from ariadne_nav.agents.travel import travel_times
from ariadne_nav.core.moves import MoveGraph


class EscapeCountV3(EscapeCount):
    def __init__(self, cfg: dict[str, Any], forward_share: float):
        super().__init__(cfg, 1, forward_share)
        self.chain = ChainSurvival(cfg, lookahead=False)

    def goal_counts(self, info: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """후보별 (살아남는 다음 선택지 기대 개수, 안전한 길로 도착하는 시간, 후보 번호)."""
        view = info["view"]
        allowed = np.flatnonzero(info["action_mask"])
        cells = info["candidates"][allowed]
        nodes, to_goal = info["nodes"], info["to_goal"]
        node_r, node_c = nodes[:, 0], nodes[:, 1]
        node_goal = to_goal[node_r, node_c]

        risk = view.risk_map()
        move_cost = info["move_cost"]
        safe_cost = np.where(risk < self.threshold, move_cost, np.inf)
        safe_cost[view.pos] = move_cost[view.pos]
        graph: MoveGraph = info.get("graph") or MoveGraph(move_cost)
        arrive = travel_times(safe_cost, view.pos, graph)[cells[:, 0], cells[:, 1]]

        to_cand = self.chain.scores(info)["to_cand"]
        loss = cell_loss(risk).ravel()
        node_index = node_r * graph.width + node_c

        expected = np.zeros(allowed.size)
        for i, cell in enumerate(map(tuple, cells.tolist())):
            if not np.isfinite(arrive[i]) or not np.isfinite(to_cand[i]):
                continue
            reach_in = np.exp(-to_cand[i])
            if cell == view.goal:
                expected[i] = reach_in * len(nodes) if arrive[i] <= self.hop_ticks else -1.0
                continue
            dist, pred = graph.search(move_cost, cell, limit=self.hop_ticks)
            raw = dist.ravel()
            pick = (node_goal < to_goal[cell]) & (np.ceil(raw[node_index]) <= self.hop_ticks)
            if not pick.any():
                continue
            onward = _tree_loss(raw, pred, loss, cell[0] * graph.width + cell[1], self.hop_ticks)
            expected[i] = reach_in * float(np.exp(-onward[node_index[pick]]).sum())
        return expected, arrive, allowed


def _tree_loss(dist: np.ndarray, pred: np.ndarray, loss: np.ndarray, start: int, limit: float) -> np.ndarray:
    """가장 빠른 길 나무를 따라 start에서 각 칸까지의 손실 합 (start 칸은 빼고 도착 칸은 넣는다).
    dist는 올림 전 값이라 이전 칸이 항상 먼저 처리된다."""
    reached = np.flatnonzero(dist <= limit)
    order = reached[np.argsort(dist[reached], kind="stable")]
    acc = np.full(dist.size, np.inf)
    acc[start] = 0.0
    for idx in order.tolist():
        if idx == start:
            continue
        p = int(pred[idx])
        if p >= 0 and np.isfinite(acc[p]):
            acc[idx] = acc[p] + loss[idx]
    return acc
