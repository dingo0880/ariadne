"""시간까지 보는 이어질 가능성 규칙 (ChainSurvival d1t). 11/30 H1 조건 실험. 고정한 d1(chain_survival.py)은 그대로 둔다.

d1은 후보에서 목표까지의 "위험"만 이어서 보고, 늦는지와 동점 처리는 위험을 뺀 지형 기준 시간으로 한다.
그래서 알려진 위험이 앞길을 막으면 돌아가는 시간을 모른다. 막다른 상태는 "남은 시간 안에 살아서 갈 길이
없는 상태"(CLAUDE.md 11장)이므로, d1t는 목표까지의 시간도 알려진 위험 칸(추정 위험 ≥ risk_filter_threshold)을
피해 돌아가는 길로 잰다. 그 밖(후보까지 손실, 목표까지 손실, 정렬 순서)은 d1과 같다.
안전하게 돌아가는 길이 없으면 지형 기준 시간을 쓴다 (그때는 목표까지 손실이 크다).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ariadne_nav.agents.chain_survival import ChainSurvival


class ChainSurvivalTime(ChainSurvival):
    def __init__(self, cfg: dict[str, Any]):
        super().__init__(cfg, lookahead=True)
        self.block_risk = float(cfg["action"]["risk_filter_threshold"])

    def act(self, obs: dict[str, np.ndarray], info: dict[str, Any]) -> int:
        s = self.scores(info)
        allowed, arrive = s["allowed"], s["arrive"]
        view = info["view"]
        cells = info["candidates"][allowed]
        risk = view.risk_map()
        safe_cost = np.where(risk >= self.block_risk, np.inf, info["move_cost"])
        safe = info["graph"].times(safe_cost, view.goal, reverse=True)[cells[:, 0], cells[:, 1]]
        left = np.where(np.isfinite(safe), safe, s["left"])
        late = ~np.isfinite(arrive) | (arrive + left > view.deadline_ticks)
        if late.all():
            return int(allowed[np.nan_to_num(arrive + left, nan=np.inf, posinf=1e18).argmin()])
        total = s["to_cand"] + s["after"]
        total = np.where(np.isfinite(total), total, 1e18)
        best = np.lexsort((np.nan_to_num(arrive, posinf=1e18), np.nan_to_num(left, posinf=1e18), total, late))[0]
        return int(allowed[best])
