"""Greedy. 지금 가장 안전해 보이는 후보 중 가까운 곳으로 간다."""

from __future__ import annotations

from typing import Any

import numpy as np

from ariadne_nav.agents.travel import travel_times


class Greedy:
    def __init__(self, cfg: dict[str, Any]):
        self.risk_weight = float(cfg["pathing"]["risk_weight"])

    def act(self, obs: dict[str, np.ndarray], info: dict[str, Any]) -> int:
        view = info["view"]
        cells = info["candidates"]
        allowed = np.flatnonzero(info["action_mask"])
        risk = view.risk_map()
        times = travel_times(info["move_cost"] + self.risk_weight * risk, view.pos, info.get("graph"))
        rr, cc = cells[allowed, 0], cells[allowed, 1]
        to_goal = np.zeros(allowed.size)
        if view.goal is not None:
            gap = info.get("goal_gap")
            to_goal = gap[rr, cc] if gap is not None else np.hypot(rr - view.goal[0], cc - view.goal[1])
        best = np.lexsort((times[rr, cc], to_goal, risk[rr, cc]))[0]
        return int(allowed[best])
