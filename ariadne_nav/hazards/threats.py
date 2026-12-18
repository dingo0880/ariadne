"""칸을 정해 놓고 그 틱에 죽일 수 있는 위협들.

숨은 적, 드론, 포격이 여기 있다. 전부 에이전트와 무관한 자기 난수로만 전개되므로
같은 시드면 어떤 에이전트를 넣어도 같은 곳에서 같은 일이 일어난다. 그래서 신은 틱마다
어느 칸이 위험한지 미리 계산할 수 있다. 사망 판정 난수도 미리 정해져 있다.
"""

from __future__ import annotations

import numpy as np

from ariadne_nav.core.board import DIRS, SQRT2, Board, Terrain
from ariadne_nav.hazards.model import DistanceProfile, Dynamics, HazardSpec, ViewerHeight
from ariadne_nav.sensing.belief import TrackBelief
from ariadne_nav.sensing.los import Viewshed, disc_cells

Cell = tuple[int, int]

# 45도마다 한 방향. index = 각도를 45도로 나눈 값
_STEPS = np.array([(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)], dtype=np.int64)
_STEP_COST = np.array([1.0, SQRT2] * 4)
_DIR_INDEX = np.array([DIRS.index((int(dy), int(dx))) for dy, dx in _STEPS])
_OPEN_TERRAIN = (int(Terrain.GRASS), int(Terrain.ROAD), int(Terrain.WATER))


def speed_in_cells(spec: HazardSpec, board: Board, tick_s: float) -> float:
    """m/s를 틱당 칸 수로 바꾼다."""
    return spec.speed_mps * tick_s / board.cell_m


class ThreatLayer:
    """틱마다 위험한 칸이 정해지는 위협의 공통 틀."""

    spec: HazardSpec
    belief: TrackBelief | None = None
    detect_radius: int = 0

    def evolve(self) -> None:
        raise NotImplementedError

    def hits(self, cell: Cell) -> bool:
        """이번 틱에 이 칸에 있으면 죽는가."""
        return False

    def strike_cells(self) -> np.ndarray:
        """이번 틱에 위험한 칸 번호 전부. hits와 항상 같은 답이다."""
        return np.zeros(0, dtype=np.int64)

    def danger_now(self) -> np.ndarray:
        """시작할 때 피해야 하는 칸. 출발지 규칙이 쓴다."""
        return np.zeros(self.shape, dtype=bool)

    def sense(self, rr: np.ndarray, cc: np.ndarray, rng: np.random.Generator) -> int:
        return 0

    def hear(self, pos: Cell, rng: np.random.Generator) -> None:
        """소리 힌트. 난수 개수는 숨은 정보와 무관해야 한다."""


class EnemyLayer(ThreatLayer):
    """숨은 적. 사거리 안의 가시선에 들어온 칸을 틱마다 일정 확률로 쏜다.

    사거리는 거리 프로필에 따라 지형 보정을 받는다. 움직이는 적은 에이전트를 쫓지 않고
    방향을 조금씩 바꾸며 돌아다닌다.
    """

    def __init__(
        self,
        spec: HazardSpec,
        board: Board,
        cells: np.ndarray,
        rng: np.random.Generator,
        tick_s: float,
        forest_block_cells: int,
    ):
        self.spec = spec
        self.rng = rng
        self.board = board
        self.shape = board.shape
        self.width = board.shape[1]
        self.forest_block = forest_block_cells
        self.pos = cells.astype(np.int64).copy()
        n = len(self.pos)
        self.truth = np.zeros(board.shape, dtype=bool)
        self.speed = speed_in_cells(spec, board, tick_s)
        self.turn_sd = float(spec.params.get("turn_sd", 0.4))
        self.eye = float(spec.params.get("eye_height_m", 1.7))
        self.heading = rng.uniform(0.0, 2.0 * np.pi, n)
        self.budget = np.zeros(n)
        self.firing = np.zeros(n, dtype=bool)
        self.roll = np.ones(n)
        # 시야 부채꼴. 360도면 사방을 본다 (바깥 판의 적)
        self.fov = float(spec.params.get("fov_deg", 360.0))
        # 낮은 가구·창문 너머의 칸은 맞힐 확률이 shield배, 그 뒤의 적은 발견 확률이 conceal배다
        self.shield = float(spec.params.get("shield", 1.0))
        self.conceal = float(spec.params.get("conceal", 1.0))
        self.detect_radius = board.cells_for(spec.detect_radius_m) if spec.detect_radius_m > 0 else 0
        self._place_truth()

        fixed = spec.dynamics is Dynamics.STATIC
        decay = 1.0 if fixed else float(spec.params.get("track_decay", 0.9))
        self.belief = TrackBelief(board.shape, decay, board.cells_for(spec.range_m) if spec.range_m > 0 else 0)

        hint = spec.params.get("hint") or {}
        radius = float(hint.get("radius_m", 0.0))
        self.hear_radius = board.cells_for(radius) if radius > 0.0 else 0
        self.hint_prob = float(hint.get("prob", 0.0))
        self.hint_noise = board.cells_for(float(hint.get("noise_m", 0.0))) if hint.get("noise_m") else 0
        self.hint_blob = board.cells_for(float(hint.get("blob_m", 0.0))) if hint.get("blob_m") else 1
        self.hint_value = float(hint.get("value", 0.0))

        self._sheds: dict[int, Viewshed] = {}
        self._cover: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
        self.facing: np.ndarray | None = None
        if self.fov < 360.0:
            self.facing = self.heading.copy() if spec.dynamics is Dynamics.MOVE else self._face_doors(rng)

    # 전개 -------------------------------------------------------------------------

    def _place_truth(self) -> None:
        self.truth[:] = False
        if len(self.pos):
            self.truth[self.pos[:, 0], self.pos[:, 1]] = True

    def _face_doors(self, rng: np.random.Generator) -> np.ndarray:
        """고정된 적은 보이는 문 중 가장 가까운 문을 본다. 문이 안 보이면 아무 쪽이나 본다."""
        door = self.board.terrain == int(Terrain.DOOR)
        facing = rng.uniform(0.0, 2.0 * np.pi, len(self.pos))
        for i, (r, c) in enumerate(self.pos.tolist()):
            seen = np.argwhere(self._shed_for((r, c)).compute((r, c)) & door)
            if len(seen):
                dr, dc = (seen - (r, c)).T
                k = int(np.hypot(dr, dc).argmin())
                facing[i] = float(np.arctan2(dr[k], dc[k]))
        return facing

    def evolve(self) -> None:
        n = len(self.pos)
        draws = self.rng.random(n)
        self.roll = draws
        self.firing = draws < self.spec.death_prob
        if self.spec.dynamics is Dynamics.MOVE and n:
            self._walk(self.rng.normal(0.0, self.turn_sd, n))
            self._place_truth()
            if self.facing is not None:
                self.facing = self.heading.copy()

    def _walk(self, turn: np.ndarray) -> None:
        self.heading += turn
        index = np.floor((self.heading + np.pi / 8.0) / (np.pi / 4.0)).astype(np.int64) % 8
        h, w = self.shape
        target = self.pos + _STEPS[index]
        inside = (target[:, 0] >= 0) & (target[:, 0] < h) & (target[:, 1] >= 0) & (target[:, 1] < w)
        safe = np.where(inside[:, None], target, self.pos)
        cost = self.board.move_cost
        need = cost[safe[:, 0], safe[:, 1]] * _STEP_COST[index]
        # 사람과 같은 걸음 규칙을 따른다. 모서리를 스치거나 절벽을 건너지 못한다.
        side_a = np.isfinite(cost[self.pos[:, 0], safe[:, 1]])
        side_b = np.isfinite(cost[safe[:, 0], self.pos[:, 1]])
        blocked = ~inside | ~np.isfinite(need) | ~side_a | ~side_b
        if self.board.blocked_steps is not None:
            blocked |= self.board.blocked_steps[_DIR_INDEX[index], self.pos[:, 0], self.pos[:, 1]]
        self.budget += self.speed
        go = ~blocked & (self.budget >= need)
        self.pos[go] = target[go]
        self.budget[go] -= need[go]
        self.budget[blocked] = 0.0
        # 막히면 옆으로 돈다. 돌 방향도 이미 뽑은 난수로 정한다.
        self.heading[blocked] += np.where(turn[blocked] >= 0.0, 1.0, -1.0) * (np.pi / 2.0)

    # 판정 -------------------------------------------------------------------------

    def _range_m(self, cell: Cell) -> float:
        """거리 프로필의 지형 보정을 반영한 사거리."""
        profile = self.spec.profile
        if profile is None or profile is DistanceProfile.MID:
            return self.spec.range_m
        open_ground = int(self.board.terrain[cell]) in _OPEN_TERRAIN
        if profile is DistanceProfile.CLOSE:
            return self.spec.range_m * (0.5 if open_ground else 1.5)
        return self.spec.range_m * (1.5 if open_ground else 0.5)

    def _shed_for(self, cell: Cell) -> Viewshed:
        radius = self.board.cells_for(self._range_m(cell))
        shed = self._sheds.get(radius)
        if shed is None:
            roof = self.spec.viewer_height is ViewerHeight.HIGH
            shed = Viewshed(self.board, radius * self.board.cell_m, self.eye, self.forest_block, roof)
            self._sheds[radius] = shed
        return shed

    def _sector(self, i: int) -> int | None:
        """부채꼴 방향을 16칸으로 나눈 번호. 사방을 보면 None이다."""
        if self.facing is None:
            return None
        return int(np.rint(self.facing[i] / (np.pi / 8.0))) % 16

    def _split(self, cell: Cell, sector: int | None) -> tuple[np.ndarray, np.ndarray]:
        """이 자리에서 쏠 수 있는 칸 번호 (드러난 칸, 낮은 가구·창문 너머 칸). World와 신이 같은 계산을 쓴다."""
        key = (cell, sector)
        known = self._cover.get(key)
        if known is not None:
            return known
        seen, behind = self._shed_for(cell).compute_split(cell)
        if sector is not None:
            h, w = self.shape
            yy, xx = np.mgrid[0:h, 0:w]
            angle = np.arctan2(yy - cell[0], xx - cell[1]) - sector * (np.pi / 8.0)
            off = np.abs((angle + np.pi) % (2.0 * np.pi) - np.pi)
            cone = off <= np.deg2rad(self.fov) / 2.0
            cone[cell] = True
            seen = seen & cone
            behind = behind & cone
        found = (np.flatnonzero(seen & ~behind), np.flatnonzero(behind))
        self._cover[key] = found
        return found

    def _covered(self, cell: Cell) -> np.ndarray:
        """이 자리에서 쏠 수 있는 칸 번호 전부. 사방을 보는 적의 시야다."""
        exposed, behind = self._split(cell, None)
        return np.union1d(exposed, behind)

    def _targets(self, i: int) -> list[np.ndarray]:
        """이번 틱에 적 i가 맞히는 칸들."""
        spot = (int(self.pos[i, 0]), int(self.pos[i, 1]))
        exposed, behind = self._split(spot, self._sector(i))
        out = []
        if self.firing[i]:
            out.append(exposed)
            # 가구·창문 너머는 같은 난수가 더 작아야 맞는다
            if self.shield >= 1.0 or self.roll[i] < self.spec.death_prob * self.shield:
                out.append(behind)
        return out

    def hits(self, cell: Cell) -> bool:
        target = cell[0] * self.width + cell[1]
        for i in np.flatnonzero(self.firing).tolist():
            if any(np.any(part == target) for part in self._targets(i)):
                return True
        return False

    def strike_cells(self) -> np.ndarray:
        parts = [part for i in np.flatnonzero(self.firing).tolist() for part in self._targets(i)]
        if not parts:
            return np.zeros(0, dtype=np.int64)
        return np.concatenate(parts)

    def danger_now(self) -> np.ndarray:
        out = np.zeros(self.shape, dtype=bool)
        for i in range(len(self.pos)):
            spot = (int(self.pos[i, 0]), int(self.pos[i, 1]))
            exposed, behind = self._split(spot, self._sector(i))
            out.ravel()[exposed] = True
            out.ravel()[behind] = True
        return out

    # 관측 -------------------------------------------------------------------------

    def sense(self, rr: np.ndarray, cc: np.ndarray, rng: np.random.Generator, conceal: np.ndarray | None = None) -> int:
        # 난수 개수는 살펴본 칸 수로만 정해진다 (숨은 정보와 무관)
        draws = rng.random(rr.size)
        chance = self.spec.detect_prob
        if conceal is not None:
            chance = np.where(conceal, chance * self.conceal, chance)
        found = self.truth[rr, cc] & (draws < chance)
        self.belief.fade()
        return self.belief.sight(rr[found], cc[found])

    def hear(self, pos: Cell, rng: np.random.Generator) -> None:
        if self.hear_radius == 0:
            return
        draws = rng.random((len(self.pos), 3))
        distance = np.hypot(self.pos[:, 0] - pos[0], self.pos[:, 1] - pos[1])
        heard = (distance <= self.hear_radius) & (draws[:, 0] < self.hint_prob)
        h, w = self.shape
        for i in np.flatnonzero(heard).tolist():
            shift = np.rint((draws[i, 1:] * 2.0 - 1.0) * self.hint_noise).astype(np.int64)
            r = int(np.clip(self.pos[i, 0] + shift[0], 0, h - 1))
            c = int(np.clip(self.pos[i, 1] + shift[1], 0, w - 1))
            rr, cc = disc_cells(self.shape, (r, c), self.hint_blob)
            self.belief.hint(rr, cc, self.hint_value)


class ReconDroneLayer(ThreatLayer):
    """정찰 드론. 정해진 지점들을 날아다니며, 위쪽 가림이 없는 칸만 본다."""

    def __init__(self, spec: HazardSpec, board: Board, count: int, rng: np.random.Generator, tick_s: float):
        self.spec = spec
        self.rng = rng
        self.shape = board.shape
        self.width = board.shape[1]
        h, w = board.shape
        self.span = np.array([h - 1, w - 1], dtype=np.float64)
        self.xy = rng.uniform(0.0, 1.0, (count, 2)) * self.span
        self.target = rng.uniform(0.0, 1.0, (count, 2)) * self.span
        self.speed = speed_in_cells(spec, board, tick_s)
        self.radius = board.cells_for(spec.range_m)
        self.open_sky = board.top_cover < 1.0
        self.truth = np.zeros(board.shape, dtype=bool)
        self.cells = np.rint(self.xy).astype(np.int64)
        self._mark()
        self.detect_radius = board.cells_for(spec.detect_radius_m) if spec.detect_radius_m > 0 else 0
        self.belief = TrackBelief(
            board.shape,
            float(spec.params.get("track_decay", 0.8)),
            self.radius,
            self.open_sky,
        )
        reach = np.arange(-self.radius, self.radius + 1)
        dy, dx = np.meshgrid(reach, reach, indexing="ij")
        keep = dy**2 + dx**2 <= (self.radius + 0.5) ** 2
        self._dy, self._dx = dy[keep], dx[keep]

    def _mark(self) -> None:
        self.truth[:] = False
        if len(self.cells):
            self.truth[self.cells[:, 0], self.cells[:, 1]] = True

    def evolve(self) -> None:
        count = len(self.xy)
        fresh = self.rng.uniform(0.0, 1.0, (count, 2)) * self.span
        if count == 0:
            return
        delta = self.target - self.xy
        distance = np.hypot(delta[:, 0], delta[:, 1])
        arrived = distance <= self.speed
        moving = ~arrived
        self.xy[moving] += delta[moving] / distance[moving, None] * self.speed
        self.xy[arrived] = self.target[arrived]
        self.target[arrived] = fresh[arrived]
        self.cells = np.rint(self.xy).astype(np.int64)
        self._mark()

    def in_view(self, cell: Cell) -> bool:
        if not self.open_sky[cell] or len(self.cells) == 0:
            return False
        gap = (self.cells[:, 0] - cell[0]) ** 2 + (self.cells[:, 1] - cell[1]) ** 2
        return bool(np.any(gap <= (self.radius + 0.5) ** 2))

    def view_cells(self) -> np.ndarray:
        if len(self.cells) == 0:
            return np.zeros(0, dtype=np.int64)
        rr = (self.cells[:, 0, None] + self._dy).ravel()
        cc = (self.cells[:, 1, None] + self._dx).ravel()
        h, w = self.shape
        inside = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
        rr, cc = rr[inside], cc[inside]
        keep = self.open_sky[rr, cc]
        return np.unique(rr[keep] * self.width + cc[keep])

    def sense(self, rr: np.ndarray, cc: np.ndarray, rng: np.random.Generator) -> int:
        draws = rng.random(rr.size)
        found = self.truth[rr, cc] & (draws < self.spec.detect_prob)
        self.belief.fade()
        return self.belief.sight(rr[found], cc[found])


class AttackDroneLayer(ThreatLayer):
    """공격 드론. 정찰 드론 시야 안의 칸을 그 틱에 일정 확률로 공격한다."""

    def __init__(self, spec: HazardSpec, spotter: ReconDroneLayer, rng: np.random.Generator):
        self.spec = spec
        self.rng = rng
        self.spotter = spotter
        self.shape = spotter.shape
        self.truth = np.zeros(spotter.shape, dtype=bool)
        self.firing = False

    def evolve(self) -> None:
        self.firing = bool(self.rng.random() < self.spec.death_prob)

    def hits(self, cell: Cell) -> bool:
        return self.firing and self.spotter.in_view(cell)

    def strike_cells(self) -> np.ndarray:
        return self.spotter.view_cells() if self.firing else np.zeros(0, dtype=np.int64)


class ShellingLayer(ThreatLayer):
    """포격. 감시 구역 안에 있으면 그 틱에 감시 강도에 비례한 확률로 맞는다.

    틱마다 난수 하나를 뽑아 강도가 높은 칸부터 위험해진다. 감시 구역에 오래 있을수록
    맞을 확률이 쌓이는 것과 같다.
    """

    def __init__(self, spec: HazardSpec, watch: np.ndarray, rng: np.random.Generator):
        self.spec = spec
        self.rng = rng
        self.shape = watch.shape
        self.chance = watch.astype(np.float64) * spec.death_prob
        self.truth = np.zeros(watch.shape, dtype=bool)
        self.roll = 1.0

    def evolve(self) -> None:
        self.roll = float(self.rng.random())

    def hits(self, cell: Cell) -> bool:
        return self.roll < float(self.chance[cell])

    def strike_cells(self) -> np.ndarray:
        if self.roll >= self.spec.death_prob:
            return np.zeros(0, dtype=np.int64)
        return np.flatnonzero(self.roll < self.chance)


class CollapseLayer(ThreatLayer):
    """붕괴. 불에 오래 달궈진 자리가 무너져 그 순간 주변 칸에 있으면 죽는다.

    자리마다 불의 세기를 틱마다 쌓고, 정해진 양을 넘으면 그 틱부터 duration_ticks 동안 무너진다.
    불은 에이전트와 무관하게 번지므로 무너지는 때도 미리 정해진다. 어디가 무너질지는 보이지 않는다.
    """

    def __init__(self, spec: HazardSpec, board: Board, cells: np.ndarray, heat_from):
        self.spec = spec
        self.shape = board.shape
        self.width = board.shape[1]
        self.spots = cells.astype(np.int64)
        self.heat_from = heat_from
        self.limit = float(spec.params["heat_to_collapse"])
        self.duration = int(spec.params.get("duration_ticks", 3))
        self.radius = board.cells_for(spec.range_m) if spec.range_m > 0 else 0
        self.heat = np.zeros(len(self.spots))
        self.since = np.full(len(self.spots), -1)
        self.truth = np.zeros(board.shape, dtype=bool)
        if len(self.spots):
            self.truth[self.spots[:, 0], self.spots[:, 1]] = True
        self.areas = [disc_cells(board.shape, (int(r), int(c)), self.radius) for r, c in self.spots.tolist()]

    def evolve(self) -> None:
        if not len(self.spots):
            return
        self.heat += self.heat_from.truth[self.spots[:, 0], self.spots[:, 1]]
        started = (self.since < 0) & (self.heat >= self.limit)
        self.since[started] = 0
        self.since[self.since >= 0] += 1

    def _falling(self) -> np.ndarray:
        return np.flatnonzero((self.since >= 1) & (self.since <= self.duration))

    def hits(self, cell: Cell) -> bool:
        for i in self._falling().tolist():
            rr, cc = self.areas[i]
            if np.any((rr == cell[0]) & (cc == cell[1])):
                return True
        return False

    def strike_cells(self) -> np.ndarray:
        falling = self._falling().tolist()
        if not falling:
            return np.zeros(0, dtype=np.int64)
        return np.concatenate([self.areas[i][0] * self.width + self.areas[i][1] for i in falling])
