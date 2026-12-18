"""EscapeCount v4 (11/24, 목표형 판). 가능성 규칙과 선택지 수를 합친 버전. 앞 버전들은 그대로 둔다.

배경 (개발 시드 100~199, 600판):
- 가능성 규칙 d1(v1)이 가장 강했다 (357판). EscapeCount v3(살아남는 선택지 기대 개수 + 전진 필터)는
  첫 묶음에서만 좋았고 둘째 묶음에서는 Greedy보다 낮았다.
- 판단의 절반 넘게는 후보들의 위험 손실이 모두 0이라, 가능성 규칙은 "목표에 가까운 후보"로 고른다.

v4는 고르는 순서를 이렇게 둔다.
  1) 늦는 후보는 뒤로 (가능성 규칙과 같음)
  2) 후보까지 손실 + 후보에서 목표까지 최소 손실이 가장 작은 후보들 (가능성 규칙 d1과 같음)
  3) (forward_share가 있으면) 전진이 모자란 후보는 뒤로
  4) 살아남는 다음 선택지의 기대 개수가 많은 후보 (v3와 같은 계산)
  5) 목표까지 시간, 도착 시간
손실 차이가 있으면 가능성 규칙과 같은 후보를 고르고, 손실로 가려지지 않을 때만 선택지 수를 본다.
2)의 "가장 작은"은 1e-5 안의 차이를 같다고 본다 (d1에는 걸음마다 1e-9가 더해져 정확히 같지 않다).
선택지 수는 2)에서 남은 후보에만 계산한다 (결과는 같고 빠르다).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ariadne_nav.agents.chain_survival import ChainSurvival, cell_loss
from ariadne_nav.agents.escape_count_v3 import _tree_loss
from ariadne_nav.core.moves import MoveGraph

TIE = 1e-5


class EscapeCountV4:
    def __init__(self, cfg: dict[str, Any], forward_share: float | None = None):
        self.chain = ChainSurvival(cfg, lookahead=True)
        self.hop_ticks = float(cfg["escape"]["hop_ticks"])
        self.forward_share = forward_share

    def expected_options(self, info: dict[str, Any], cells: np.ndarray, to_cand: np.ndarray, arrive: np.ndarray, which: np.ndarray) -> np.ndarray:
        """which에 든 후보마다 살아남는 다음 선택지의 기대 개수 (v3와 같은 정의)."""
        view = info["view"]
        nodes, to_goal = info["nodes"], info["to_goal"]
        node_r, node_c = nodes[:, 0], nodes[:, 1]
        node_goal = to_goal[node_r, node_c]
        move_cost = info["move_cost"]
        graph: MoveGraph = info["graph"]
        loss = cell_loss(view.risk_map()).ravel()
        node_index = node_r * graph.width + node_c
        out = np.zeros(len(cells))
        for i in np.flatnonzero(which).tolist():
            cell = tuple(int(x) for x in cells[i])
            if not np.isfinite(to_cand[i]):
                continue
            reach_in = np.exp(-to_cand[i])
            if cell == view.goal:
                # v2·v3와 같이 목표가 한 단계 안이면 가장 많은 수, 아니면 가장 적은 수
                out[i] = reach_in * len(nodes) if arrive[i] <= self.hop_ticks else -1.0
                continue
            dist, pred = graph.search(move_cost, cell, limit=self.hop_ticks)
            raw = dist.ravel()
            pick = (node_goal < to_goal[cell]) & (np.ceil(raw[node_index]) <= self.hop_ticks)
            if pick.any():
                onward = _tree_loss(raw, pred, loss, cell[0] * graph.width + cell[1], self.hop_ticks)
                out[i] = reach_in * float(np.exp(-onward[node_index[pick]]).sum())
        return out

    def act(self, obs: dict[str, np.ndarray], info: dict[str, Any]) -> int:
        s = self.chain.scores(info)
        allowed, arrive, left = s["allowed"], s["arrive"], s["left"]
        view = info["view"]
        late = ~np.isfinite(arrive) | (arrive + left > view.deadline_ticks)
        if late.all():
            return int(allowed[np.nan_to_num(arrive + left, nan=np.inf, posinf=1e18).argmin()])
        total = s["to_cand"] + s["after"]
        total = np.where(np.isfinite(total), total, 1e18)
        best_total = float(total[~late].min())
        top = ~late & (total <= best_total + TIE)
        level = np.where(top, 0.0, total)  # 가장 작은 무리는 같은 값으로 둔다
        cells = info["candidates"][allowed]
        back = np.zeros(len(cells), dtype=bool)
        if self.forward_share is not None:
            gain = info["to_goal"][view.pos] - info["to_goal"][cells[:, 0], cells[:, 1]]
            ring = ~late & ~np.all(cells == np.array(view.goal), axis=1)
            if ring.any():
                back = gain < self.forward_share * float(gain[ring].max())
        options = self.expected_options(info, cells, s["to_cand"], arrive, top)
        keys = (np.nan_to_num(arrive, posinf=1e18), np.nan_to_num(left, posinf=1e18), -options, back, level, late)
        return int(allowed[np.lexsort(keys)[0]])
