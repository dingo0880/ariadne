"""실제 경기 기록으로 만든 숨은 적 (배그 재현 판, 11/29 CLAUDE.md 7장).

킬 하나가 적 하나다. 킬한 사람이 서 있던 칸에, 킬 시각 앞 `before_s`초부터 뒤 `after_s`초까지만 있다.
그동안 사거리(그 킬의 거리, 최소·최대는 설정) 안의 가시선에 들어온 칸을 틱마다 사망 확률로 쏜다.
봇이 낸 킬은 사망 확률에 `bot_scale`(보정용 경기에서 잼)을 곱한다.

전개는 기록과 이 레이어의 난수로만 정해진다. 틱마다 적 수만큼 난수를 뽑으므로 에이전트와 무관하다.
그래서 신이 틱마다 위험한 칸을 미리 안다. 판정 규칙(가시선, 사망 판정)은 숨은 적(`EnemyLayer`)과 같다.
"""

from __future__ import annotations

import numpy as np

from ariadne_nav.core.board import Board
from ariadne_nav.hazards.model import HazardSpec
from ariadne_nav.hazards.threats import EnemyLayer
from ariadne_nav.sensing.los import Viewshed

Cell = tuple[int, int]


class RecordedEnemyLayer(EnemyLayer):
    def __init__(
        self,
        spec: HazardSpec,
        board: Board,
        cells: np.ndarray,
        start_tick: np.ndarray,
        end_tick: np.ndarray,
        radius_cells: np.ndarray,
        prob: np.ndarray,
        rng: np.random.Generator,
        forest_block_cells: int,
    ):
        self.start_tick = np.asarray(start_tick, dtype=np.int64)
        self.end_tick = np.asarray(end_tick, dtype=np.int64)
        self.radius = np.maximum(np.asarray(radius_cells, dtype=np.int64), 1)
        self.prob = np.asarray(prob, dtype=np.float64)
        self.t = 0
        self.all_pos = np.asarray(cells, dtype=np.int64).reshape(-1, 2)
        super().__init__(spec, board, self.all_pos, rng, 0.0, forest_block_cells)
        self._sheds_r: dict[int, Viewshed] = {}
        self._cover_r: dict[tuple[Cell, int], tuple[np.ndarray, np.ndarray]] = {}
        self._place_truth()

    def active(self) -> np.ndarray:
        return (self.start_tick <= self.t) & (self.t <= self.end_tick)

    def _place_truth(self) -> None:
        self.truth[:] = False
        if len(self.pos) and hasattr(self, "start_tick"):
            on = self.active()
            self.truth[self.pos[on, 0], self.pos[on, 1]] = True

    def evolve(self) -> None:
        self.t += 1
        n = len(self.pos)
        draws = self.rng.random(n)
        self.roll = draws
        self.firing = self.active() & (draws < self.prob)
        self._place_truth()

    def _split_r(self, cell: Cell, radius: int) -> tuple[np.ndarray, np.ndarray]:
        key = (cell, radius)
        found = self._cover_r.get(key)
        if found is None:
            shed = self._sheds_r.get(radius)
            if shed is None:
                shed = Viewshed(self.board, radius * self.board.cell_m, self.eye, self.forest_block, False)
                self._sheds_r[radius] = shed
            seen, behind = shed.compute_split(cell)
            found = (np.flatnonzero(seen & ~behind), np.flatnonzero(behind))
            self._cover_r[key] = found
        return found

    def _targets(self, i: int) -> list[np.ndarray]:
        if not self.firing[i]:
            return []
        spot = (int(self.pos[i, 0]), int(self.pos[i, 1]))
        return list(self._split_r(spot, int(self.radius[i])))

    def danger_now(self) -> np.ndarray:
        out = np.zeros(self.shape, dtype=bool)
        for i in np.flatnonzero(self.active()).tolist():
            spot = (int(self.pos[i, 0]), int(self.pos[i, 1]))
            for part in self._split_r(spot, int(self.radius[i])):
                out.ravel()[part] = True
        return out

    def hear(self, pos: Cell, rng: np.random.Generator) -> None:
        """소리 힌트는 쓰지 않는다 (설정에 hint가 없다)."""


def recorded_kill_layer(
    spec: HazardSpec, board: Board, kills: list[list], t0_s: float, tick_s: float, max_ticks: int,
    rng: np.random.Generator, forest_block: int,
) -> RecordedEnemyLayer:
    """경기의 킬 기록 → 레이어. t0_s는 에피소드가 시작한 경기 시각(초)이다."""
    from ariadne_nav.pubg.board import to_cell

    p = spec.params
    before, after = float(p["before_s"]), float(p["after_s"])
    lo, hi = float(p["min_range_m"]), float(p["max_range_m"])
    bot_scale = float(p["bot_scale"])
    size = board.shape[0]
    cells, starts, ends, radii, probs = [], [], [], [], []
    for t, kx, ky, _vx, _vy, dist, ktype, _vtype in kills:
        a = int(np.floor((t - before - t0_s) / tick_s))
        b = int(np.ceil((t + after - t0_s) / tick_s))
        if b < 0 or a > max_ticks:
            continue
        cells.append(to_cell(kx, ky, size))
        starts.append(a)
        ends.append(b)
        radii.append(board.cells_for(float(np.clip(dist, lo, hi))))
        probs.append(spec.death_prob * (bot_scale if ktype == "user_ai" else 1.0))
    arr = np.asarray(cells, dtype=np.int64).reshape(-1, 2)
    return RecordedEnemyLayer(spec, board, arr, np.asarray(starts), np.asarray(ends), np.asarray(radii),
                              np.asarray(probs), rng, forest_block)
