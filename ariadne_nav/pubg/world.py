"""배그 재현 판의 세계 (11/29, CLAUDE.md 7장).

엔진 파일(core·terrain·hazards·sensing)은 학습 판 캐시의 지문에 묶여 있어서 고치지 않는다.
대신 World를 상속하고, 지형 생성기는 불러올 때 GENERATORS에 등록한다 (파일은 그대로라 지문이 같다).
환경(`env/ariadne_env.py`)은 설정의 board.generator가 pubg이면 이 세계를 쓴다.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ariadne_nav.core import world as _world
from ariadne_nav.core.board import Cell
from ariadne_nav.core.world import World
from ariadne_nav.hazards.model import HazardSpec
from ariadne_nav.pubg.board import generate_pubg, match_for_seed, to_cell
from ariadne_nav.pubg.threats import recorded_kill_layer

_world.GENERATORS.setdefault("pubg", generate_pubg)


class PubgWorld(World):
    """시드가 고른 경기의 실제 착지 지점에서, 그 선수의 착지 시각에 출발한다.

    착지 지점은 칸마다 가장 먼저 내린 하나만 후보로 둔다. 같은 칸에 여럿이 내리면 출발 시각이 달라서
    출발 칸만으로는 어느 후보인지 갈리기 때문이다. 기록이 고정이라 판을 다시 만들지 않는다.
    """

    match_id: str = ""
    t0_s: float = 0.0

    def _place_spawn_by_rules(self, rules: dict[str, Any]) -> bool:
        match = match_for_seed(self.cfg, self.seed)
        self.match_id = match.match_id
        size = self.board.shape[0]
        tick_s = float(self.cfg["board"]["tick_s"])
        goal = self._goal_cell(match, size)
        low = self.board.cells_for(float(rules.get("min_goal_distance_m", 0.0)))
        min_ticks = int(rules.get("min_ticks", 1))
        first: dict[Cell, int] = {}
        for i, (t, x, y, _kind) in enumerate(match.landings):
            cell = to_cell(x, y, size)
            if cell in first or not self.reachable[cell]:
                continue
            if np.hypot(cell[0] - goal[0], cell[1] - goal[1]) < low or (match.duration_s - t) / tick_s < min_ticks:
                continue
            first[cell] = i
        if not first:
            return False
        specs = [HazardSpec.from_config(raw) for raw in self.cfg.get("hazards") or []]
        forest_block = int(self.cfg["sight"]["forest_block_cells"])
        order = self.streams.agent.permutation(np.array(sorted(first.values())))[: int(rules["max_tries"])]
        for tries, i in enumerate(order.tolist(), start=1):
            t0, x, y, _kind = match.landings[i]
            cell = to_cell(x, y, size)
            self.t0_s = float(t0)
            self.max_ticks = int(np.floor((match.duration_s - t0) / tick_s))
            self.goal = goal if self.mode == "goal" else None
            self.layers = [
                recorded_kill_layer(spec, self.board, match.kills, t0, tick_s, self.max_ticks,
                                    self.streams.hazard_rngs(spec.name)[1], forest_block)
                for spec in specs
            ]
            if not self._clear_of_hazards(rules)[cell]:
                continue
            judge = self._spawn_judge(rules)
            if judge is None or judge(cell):
                self.pos = cell
                self.spawn_tries = tries
                return True
        return False

    def _goal_cell(self, match, size: int) -> Cell:
        """마지막 원 중심에서 가장 가까운 닿는 칸."""
        last = match.zones[-1]
        reach = np.flatnonzero(self.reachable)
        rr, cc = np.unravel_index(reach, self.board.shape)
        center = to_cell(last[1], last[2], size)
        k = int(np.argmin((rr - center[0]) ** 2 + (cc - center[1]) ** 2))
        return int(rr[k]), int(cc[k])
