"""이어질 가능성 규칙 (ChainSurvival). 2026-11-20 추가, 목표형 판 전용.

후보마다 "그 후보까지 살아서 갈 가능성"을 재고, lookahead이면 "그 후보에서 목표까지 이어서
살아서 갈 가능성"을 곱한다. 가능성이 가장 높은 후보로 간다. 공개 정보(info)만 쓴다.

- 칸 하나의 위험 r = 위험 지도 값(view.risk_map(), 0~1)을 "그 칸에 들어갈 때 다칠 확률"처럼 다룬다.
  확률이 아닌 값(퍼짐형 농도, 노출)도 섞여 있으므로 근사다.
- 손실 s = -log(1 - min(r, 0.999)). 길의 생존 가능성 = exp(-길 위 s의 합).
- 후보까지의 길은 World가 실제로 걷는 길과 같다 (이동 비용 + risk_weight × 위험으로 찾은 길).
- 후보에서 목표까지는 s의 합이 가장 작은 길(가장 살 가능성이 높은 길)을 쓴다. 시간은 따로 본다.
- 늦는 후보(후보까지 시간 + 지형 기준 목표까지 시간 > 남은 시간)는 뒤로 민다. 전부 늦으면
  EscapeCount와 같이 목표까지 가장 빨리 닿는 후보로 간다.
- 같은 점수면 목표까지 시간이 짧은 후보, 그다음 빨리 닿는 후보 (Greedy와 같은 순서).

EscapeCount와의 차이: 선택지의 "개수"가 아니라 이어질 "가능성"을 본다.
lookahead=False는 같은 계산에서 목표까지의 뒷부분만 뺀 짝이다. 두 버전의 차이가 "다음까지 보느냐" 하나뿐이다.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from ariadne_nav.core.moves import MoveGraph

RISK_CAP = 0.999
BLOCKED = 1e6
EPS = 1e-9


def cell_loss(risk: np.ndarray) -> np.ndarray:
    """칸 하나를 지날 때의 손실 -log(1 - r)."""
    return -np.log1p(-np.clip(risk, 0.0, RISK_CAP))


def loss_to_goal(graph: MoveGraph, known_cost: np.ndarray, loss: np.ndarray, goal: tuple[int, int]) -> np.ndarray:
    """칸마다 그 칸에서 목표까지 가장 작은 손실의 합. 출발 칸은 빼고 도착 칸(목표)은 넣는다."""
    flat_loss = loss.ravel()
    passable = np.isfinite(known_cost.ravel())
    weight = np.where(passable[graph.target], flat_loss[graph.target] + EPS, BLOCKED)
    perm = graph.reverse_perm
    matrix = csr_matrix((weight[perm], graph.source[perm], graph.reverse_indptr), shape=(graph.n, graph.n))
    dist = dijkstra(matrix, directed=True, indices=goal[0] * graph.width + goal[1])
    dist = np.where(dist >= BLOCKED / 2.0, np.inf, dist)
    return dist.reshape(graph.shape)


class ChainSurvival:
    def __init__(self, cfg: dict[str, Any], lookahead: bool):
        self.risk_weight = float(cfg["pathing"]["risk_weight"])
        self.lookahead = lookahead

    def scores(self, info: dict[str, Any]) -> dict[str, np.ndarray]:
        """고를 수 있는 후보마다 (번호, 후보까지 손실, 목표까지 손실, 도착 시간, 목표까지 시간)."""
        view = info["view"]
        allowed = np.flatnonzero(info["action_mask"])
        cells = info["candidates"][allowed]
        graph: MoveGraph = info["graph"]
        known_cost = info["move_cost"]
        risk = view.risk_map()
        loss = cell_loss(risk)

        # World.set_subgoal과 같은 비용·같은 탐색이라 같은 길이 나온다
        dist, pred = graph.search(known_cost + self.risk_weight * risk, view.pos)
        arrive = np.ceil(dist[cells[:, 0], cells[:, 1]])
        flat_loss = loss.ravel()
        here = view.pos[0] * graph.width + view.pos[1]
        to_cand = np.full(len(cells), np.inf)
        for i, (r, c) in enumerate(cells.tolist()):
            if not np.isfinite(dist[r, c]):
                continue
            at, total = r * graph.width + c, 0.0
            while at != here:
                total += float(flat_loss[at])
                at = int(pred[at])
            to_cand[i] = total

        if self.lookahead and view.goal is not None:
            after = loss_to_goal(graph, known_cost, loss, view.goal)[cells[:, 0], cells[:, 1]]
        else:
            after = np.zeros(len(cells))
        left = info["to_goal"][cells[:, 0], cells[:, 1]]
        return {"allowed": allowed, "to_cand": to_cand, "after": after, "arrive": arrive, "left": left}

    def act(self, obs: dict[str, np.ndarray], info: dict[str, Any]) -> int:
        s = self.scores(info)
        allowed, arrive, left = s["allowed"], s["arrive"], s["left"]
        view = info["view"]
        late = ~np.isfinite(arrive) | (arrive + left > view.deadline_ticks)
        if late.all():
            # 제때 닿는 후보가 없으면 목표까지 가장 빨리 닿는 후보로 간다 (EscapeCount와 같은 규칙)
            return int(allowed[np.nan_to_num(arrive + left, nan=np.inf, posinf=1e18).argmin()])
        total = s["to_cand"] + s["after"]
        total = np.where(np.isfinite(total), total, 1e18)
        best = np.lexsort((np.nan_to_num(arrive, posinf=1e18), np.nan_to_num(left, posinf=1e18), total, late))[0]
        return int(allowed[best])
