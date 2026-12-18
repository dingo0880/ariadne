"""이어질 가능성 규칙 v2 (11/23). v1(chain_survival.py)은 그대로 두고 새로 만든다.

v1의 약점 (11/20 시드 930000번대 결과): 누적 피해 사망은 크게 줄었지만, 위험을 피해 멀리
돌아가느라 지뢰·적 사망과 시간 초과가 늘었다. 숨은 적·드론처럼 틱마다 쏘는 위협은 위험 지도에
잘 드러나지 않으므로, 오래 걸리는 길 자체를 손실로 친다.

점수 = 후보까지 손실 (+ lookahead면 후보에서 목표까지 최소 손실) + h × (후보까지 도착 시간 + 지형 기준 목표까지 시간)
- h는 "보이지 않는 위협의 틱당 손실"이다. 개발 시드에서 정한다.
- 시간 항은 d0과 d1에 똑같이 들어간다. 두 버전의 차이는 여전히 "목표까지의 위험을 보느냐" 하나다.
- h = 0이면 v1과 같다 (같은 점수, 같은 동점 처리).
- forward_share가 있으면 EscapeCount v2와 같은 전진 필터를 먼저 건다: 제때 닿는 후보 중 가장 많이
  나아가는 후보의 forward_share 이상 나아가는 후보만 앞에 두고, 나머지는 늦는 후보처럼 뒤로 민다.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ariadne_nav.agents.chain_survival import ChainSurvival


class ChainSurvivalV2(ChainSurvival):
    def __init__(self, cfg: dict[str, Any], lookahead: bool, time_loss: float = 0.0, forward_share: float | None = None):
        super().__init__(cfg, lookahead)
        self.time_loss = float(time_loss)
        self.forward_share = forward_share

    def act(self, obs: dict[str, np.ndarray], info: dict[str, Any]) -> int:
        s = self.scores(info)
        allowed, arrive, left = s["allowed"], s["arrive"], s["left"]
        view = info["view"]
        late = ~np.isfinite(arrive) | (arrive + left > view.deadline_ticks)
        if late.all():
            return int(allowed[np.nan_to_num(arrive + left, nan=np.inf, posinf=1e18).argmin()])
        back = late
        if self.forward_share is not None:
            cells = info["candidates"][allowed]
            to_goal = info["to_goal"]
            gain = to_goal[view.pos] - to_goal[cells[:, 0], cells[:, 1]]
            ring = ~late & ~np.all(cells == np.array(view.goal), axis=1)
            if ring.any():
                back = late | (gain < self.forward_share * float(gain[ring].max()))
        total = s["to_cand"] + s["after"]
        if self.time_loss > 0.0:
            total = total + self.time_loss * (arrive + left)
        total = np.where(np.isfinite(total), total, 1e18)
        best = np.lexsort((np.nan_to_num(arrive, posinf=1e18), np.nan_to_num(left, posinf=1e18), total, back))[0]
        return int(allowed[best])
