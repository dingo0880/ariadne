"""실제 위험 상태. 이 파일의 truth 값은 신과 판정만 쓴다.

동작하는 조합은 _check_supported에 적혀 있다. 나머지 조합은 해당 Step에서 구현하고,
지금 설정에 넣으면 바로 알려 준다. 적·드론·포격은 threats.py에 있다.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ariadne_nav.core.board import Board, Terrain
from ariadne_nav.hazards.chokepoints import chokepoint_map
from ariadne_nav.hazards.model import Damage, Dynamics, HazardSpec, Onset, Shape, ViewerHeight, Visibility
from ariadne_nav.hazards.score_map import ScoreMaps, place_by_score
from ariadne_nav.hazards.threats import (
    AttackDroneLayer,
    CollapseLayer,
    EnemyLayer,
    ReconDroneLayer,
    ShellingLayer,
    ThreatLayer,
)
from ariadne_nav.rng import Streams
from ariadne_nav.sensing.belief import FieldBelief, PointBelief
from ariadne_nav.sensing.los import disc_cells

Cell = tuple[int, int]


class PointLayer:
    """지뢰처럼 칸에 고정된 점형 위험."""

    def __init__(self, spec: HazardSpec, board: Board, cells: np.ndarray, prior: np.ndarray | None = None):
        self.spec = spec
        self.truth = np.zeros(board.shape, dtype=bool)
        if len(cells):
            self.truth[cells[:, 0], cells[:, 1]] = True
        self.prior = prior
        bcfg = spec.params.get("belief") or {}
        radius = float(bcfg.get("neighbor_radius_m", 0.0))
        self.belief = PointBelief(
            board.shape,
            prior,
            float(bcfg.get("neighbor_boost", 0.0)),
            board.cells_for(radius) if radius > 0.0 else 0,
        )
        self.detect_radius = board.cells_for(spec.detect_radius_m) if spec.detect_radius_m > 0 else 0

    def evolve(self) -> None:
        """고정이라 바뀌지 않는다."""

    def touched(self, cell: Cell) -> bool:
        return bool(self.truth[cell])

    def sense(self, rr: np.ndarray, cc: np.ndarray, rng: np.random.Generator) -> int:
        # 난수 개수는 살펴본 칸 수로만 정해진다 (숨은 정보와 무관)
        draws = rng.random(rr.size)
        found = self.truth[rr, cc] & (draws < self.spec.detect_prob)
        return self.belief.update(rr, cc, found, self.spec.detect_prob)


class FieldLayer:
    """번지는 농도장. 간단한 바람 치우침 확산이다."""

    def __init__(
        self,
        spec: HazardSpec,
        board: Board,
        sources: np.ndarray,
        rng: np.random.Generator,
    ):
        self.spec = spec
        self.rng = rng
        self.truth = np.zeros(board.shape, dtype=np.float32)
        self.belief = FieldBelief(board.shape)
        self.detect_radius = board.cells_for(spec.detect_radius_m) if spec.detect_radius_m > 0 else 0
        self.sources = sources
        # 문은 사람의 시야를 가리지만 가스와 불은 문틈으로 지나간다
        self.barrier = (board.side_cover >= 1.0) & (board.terrain != int(Terrain.DOOR))
        self.barrier |= np.isin(board.terrain, (int(Terrain.WINDOW), int(Terrain.TALL_FURNITURE)))
        self.t = 0

        s: dict[str, Any] = spec.params.get("spread", {})
        self.rate = float(s.get("rate", 0.0))
        self.decay = float(s.get("decay", 0.0))
        self.wind_bias = float(s.get("wind_bias", 0.0))
        self.strength = float(s.get("source_strength", 1.0))
        self.source_ticks = int(s.get("source_ticks", 0))
        self.wind_jitter = float(s.get("wind_jitter", 0.05))
        self.cutoff = float(s.get("cutoff", 0.005))
        half_life = float(spec.params.get("half_life_ticks", 0.0))
        self.fade = 0.5 ** (1.0 / half_life) if half_life > 0.0 else 1.0
        # 계단으로 위·아래층에 넘기는 비율. 연기와 불은 위로, 무거운 가스는 아래로 간다.
        self.links = board.links if board.links is not None and len(board.links) else None
        self.stair_up = float(s.get("stair_up", 0.0))
        self.stair_down = float(s.get("stair_down", 0.0))
        # 다른 위험(불)이 만들어 내는 양. build_layers가 이어 준다.
        self.feeder: FieldLayer | None = None
        self.emit = float(s.get("emit", 0.0))
        self.wind_angle = float(rng.uniform(0.0, 2.0 * np.pi))
        if len(sources):
            self.truth[sources[:, 0], sources[:, 1]] = self.strength
        patch_m = float(spec.params.get("patch_radius_m", 0.0))
        if patch_m > 0.0:
            self._paint_patches(board.shape, board.cells_for(patch_m))

    def _paint_patches(self, shape: tuple[int, int], radius: int) -> None:
        """위험원마다 가운데가 진하고 가장자리로 옅어지는 얼룩을 칠한다."""
        for r, c in self.sources.tolist():
            rr, cc = disc_cells(shape, (r, c), radius)
            fall = 1.0 - (np.hypot(rr - r, cc - c) / (radius + 1.0)) ** 2
            self.truth[rr, cc] = np.maximum(self.truth[rr, cc], (self.strength * fall).astype(np.float32))
        self.truth[self.barrier] = 0.0

    def evolve(self) -> None:
        self.t += 1
        self.wind_angle += float(self.rng.normal(0.0, self.wind_jitter))
        if self.feeder is not None:
            self.truth = np.clip(self.truth + self.emit * self.feeder.truth, 0.0, 1.0).astype(np.float32)
            self.truth[self.barrier] = 0.0
        if self.spec.dynamics is Dynamics.SPREAD:
            self._spread()
        elif self.spec.dynamics is Dynamics.SCHEDULED:
            # 정해진 일정대로 약해진다. 난수를 쓰지 않는다.
            self.truth = self.truth * self.fade
            self.truth[self.truth < self.cutoff] = 0.0
        if len(self.sources) and self.t < self.source_ticks:
            rr, cc = self.sources[:, 0], self.sources[:, 1]
            self.truth[rr, cc] = np.maximum(self.truth[rr, cc], self.strength)

    def _spread(self) -> None:
        wy, wx = np.sin(self.wind_angle), np.cos(self.wind_angle)
        b = self.wind_bias
        weights = np.array([1 + b * wy, 1 - b * wy, 1 + b * wx, 1 - b * wx], dtype=np.float32) / 4.0
        c = self.truth
        flux = self.rate * c
        new = c - flux
        new[1:, :] += flux[:-1, :] * weights[0]
        new[:-1, :] += flux[1:, :] * weights[1]
        new[:, 1:] += flux[:, :-1] * weights[2]
        new[:, :-1] += flux[:, 1:] * weights[3]
        if self.links is not None:
            flat = new.reshape(-1)
            low, high = self.links[:, 0], self.links[:, 1]
            up = self.stair_up * flat[low]
            down = self.stair_down * flat[high]
            np.add.at(flat, low, down - up)
            np.add.at(flat, high, up - down)
        new *= 1.0 - self.decay
        # 수치 계산으로 생긴 아주 옅은 값은 없는 것으로 친다
        new[self.barrier | (new < self.cutoff)] = 0.0
        self.truth = np.clip(new, 0.0, 1.0)

    def concentration(self, cell: Cell) -> float:
        return float(self.truth[cell])

    def sense(self, rr: np.ndarray, cc: np.ndarray, rng: np.random.Generator) -> int:
        # 난수는 칸 수만큼 뽑는다. 측정기는 없는 것을 있다고 읽지는 않는다.
        scale = float(self.spec.params.get("measure_noise", 0.0))
        noise = rng.normal(0.0, 1.0, rr.size) * scale
        if self.spec.detect_prob < 1.0:
            # 측정에 실패한 칸은 믿음이 그대로 남는다
            read = rng.random(rr.size) < self.spec.detect_prob
            rr, cc, noise = rr[read], cc[read], noise[read]
        truth = self.truth[rr, cc]
        reading = np.where(truth > 0.0, truth + noise, 0.0)
        # 살펴본 범위에 없던 위험이 처음 잡히면 '새 위험 발견'으로 친다
        before = self.belief.estimate[rr, cc]
        is_new = bool(reading.size) and before.max() == 0.0 and reading.max() > 0.0
        self.belief.update(rr, cc, np.clip(reading, 0.0, 1.0).astype(np.float32))
        return int(is_new)


class FireLayer(FieldLayer):
    """연료를 따라 번지는 불. 탈 것이 있는 칸이 옆 칸의 불로 붙고, 연료가 다하면 꺼진다.

    붙을지는 불의 난수로만 정해진다. 판 전체 칸 수만큼 매 틱 뽑으므로 에이전트와 무관하다.
    계단으로는 위층에 잘 붙고 아래층에는 덜 붙는다. 벽은 연료가 0이라 타지 않는다.
    """

    def __init__(self, spec: HazardSpec, board: Board, sources: np.ndarray, rng: np.random.Generator):
        super().__init__(spec, board, sources, rng)
        burn = spec.params["burn"]
        table = burn["fuel"]
        fuel = np.zeros(board.shape, dtype=np.float32)
        for name, kind in (("floor", Terrain.FLOOR), ("door", Terrain.DOOR), ("stairs", Terrain.STAIRS),
                           ("grass", Terrain.GRASS), ("forest", Terrain.FOREST)):
            fuel[board.terrain == int(kind)] = float(table.get(name, 0.0))
        self.fuel = fuel
        self.left = fuel * float(burn["burn_ticks"])
        self.ignite = float(burn["ignite"])
        self.grow = float(burn["grow"])
        self.fade_out = float(burn["fade"])
        self.start = float(burn.get("start", 0.3))
        self.up_ignite = float(burn.get("stair_up", 0.0))
        self.down_ignite = float(burn.get("stair_down", 0.0))
        self.truth[self.fuel <= 0.0] = 0.0

    def evolve(self) -> None:
        self.t += 1
        draws = self.rng.random(self.truth.shape)
        lit = self.truth > 0.0
        burning = lit & (self.left > 0.0)
        # 옆 칸 중 타는 칸 수. 상하좌우만 본다.
        near = np.zeros(self.truth.shape, dtype=np.float32)
        b = burning.astype(np.float32)
        near[1:, :] += b[:-1, :]
        near[:-1, :] += b[1:, :]
        near[:, 1:] += b[:, :-1]
        near[:, :-1] += b[:, 1:]
        chance = 1.0 - (1.0 - self.ignite) ** near
        if self.links is not None:
            flat = chance.reshape(-1)
            low, high = self.links[:, 0], self.links[:, 1]
            flat_burn = burning.reshape(-1)
            flat[high] = np.maximum(flat[high], np.where(flat_burn[low], self.up_ignite, 0.0))
            flat[low] = np.maximum(flat[low], np.where(flat_burn[high], self.down_ignite, 0.0))
        catch = ~lit & (self.left > 0.0) & (draws < chance * self.fuel)
        truth = self.truth.copy()
        truth[catch] = self.start
        growing = burning & ~catch
        truth[growing] = np.minimum(truth[growing] + self.grow, 1.0)
        self.left[lit] -= truth[lit]
        spent = lit & (self.left <= 0.0)
        truth[spent] *= 1.0 - self.fade_out
        truth[truth < self.cutoff] = 0.0
        self.truth = truth.astype(np.float32)


class BlockLayer:
    """잔해처럼 길을 막는 점형 위험. 다치지는 않고 그 칸에 들어갈 수 없을 뿐이다.

    지도에는 없어서 가까이 가야 안다. 확인한 칸만 known에 남고, 에이전트의 길찾기는
    known만 본다. 대각선은 막지 않아서 신이 지뢰 칸을 피하는 규칙과 같다.
    """

    def __init__(self, spec: HazardSpec, board: Board, cells: np.ndarray):
        self.spec = spec
        self.truth = np.zeros(board.shape, dtype=bool)
        if len(cells):
            self.truth[cells[:, 0], cells[:, 1]] = True
        self.known = np.zeros(board.shape, dtype=bool)
        self.detect_radius = board.cells_for(spec.detect_radius_m) if spec.detect_radius_m > 0 else 0

    def evolve(self) -> None:
        """고정이라 바뀌지 않는다."""

    def sense(self, rr: np.ndarray, cc: np.ndarray, rng: np.random.Generator) -> int:
        # 난수 개수는 살펴본 칸 수로만 정해진다 (숨은 정보와 무관)
        draws = rng.random(rr.size)
        found = self.truth[rr, cc] & (draws < self.spec.detect_prob) & ~self.known[rr, cc]
        self.known[rr[found], cc[found]] = True
        return int(found.sum())


HazardLayer = PointLayer | FieldLayer | ThreatLayer | BlockLayer


def _layer_kind(spec: HazardSpec) -> str | None:
    """이 성질 조합을 어떤 레이어로 만드는지. 아직 없으면 None."""
    present = spec.onset is Onset.PRESENT
    triggered = spec.onset is Onset.TRIGGERED
    if spec.shape is Shape.POINT:
        if present and spec.dynamics is Dynamics.STATIC and spec.damage is Damage.INSTANT_DEATH:
            return "mine"
        if present and spec.dynamics is Dynamics.STATIC and spec.damage is Damage.BLOCK:
            return "block"
        if present and spec.dynamics in (Dynamics.STATIC, Dynamics.MOVE) and spec.damage is Damage.LETHAL_PROB:
            return "enemy"
        if present and spec.dynamics is Dynamics.MOVE and spec.damage is Damage.MODIFIER:
            return "recon_drone"
        if triggered and spec.dynamics is Dynamics.MOVE and spec.damage is Damage.LETHAL_PROB:
            return "attack_drone"
        if triggered and spec.dynamics is Dynamics.STATIC and spec.damage is Damage.LETHAL_PROB:
            return "collapse"
    if spec.shape is Shape.FIELD:
        moving = (Dynamics.SPREAD, Dynamics.STATIC, Dynamics.SCHEDULED)
        if present and spec.dynamics in moving and spec.damage in (Damage.CUMULATIVE, Damage.MODIFIER):
            return "field"
        if triggered and spec.dynamics is Dynamics.STATIC and spec.damage is Damage.LETHAL_PROB:
            return "shelling"
    return None


def _check_supported(spec: HazardSpec) -> None:
    if _layer_kind(spec) is None:
        raise NotImplementedError(
            f"'{spec.name}' 조합은 아직 구현되지 않았습니다: "
            f"{spec.shape.name}/{spec.dynamics.name}/{spec.damage.name}/{spec.onset.name}"
        )


def _open_cells(board: Board, spawn: Cell | None, clearance: int) -> np.ndarray:
    """위험을 놓을 수 있는 칸. 통행 가능하고 출발지에서 떨어져 있어야 한다."""
    if spawn is None:
        return board.passable.copy()
    h, w = board.shape
    yy, xx = np.mgrid[0:h, 0:w]
    far = (yy - spawn[0]) ** 2 + (xx - spawn[1]) ** 2 > clearance * clearance
    return board.passable & far


def _scatter(
    count: int, board: Board, spawn: Cell, clearance: int, rng: np.random.Generator
) -> np.ndarray:
    """통행 가능한 칸에 균일 무작위로 놓는다. 위치 규칙(배치 점수 지도)은 Step 4에서 만든다."""
    idx = np.flatnonzero(_open_cells(board, spawn, clearance))
    count = min(count, idx.size)
    if count == 0:
        return np.zeros((0, 2), dtype=np.int64)
    chosen = rng.choice(idx, size=count, replace=False)
    return np.stack(np.unravel_index(chosen, board.shape), axis=1)


def _bands(
    count: int,
    board: Board,
    spawn: Cell,
    clearance: int,
    placement: dict[str, Any],
    rng: np.random.Generator,
    focus: tuple[float, float] | None = None,
) -> np.ndarray:
    """직선 띠 위에 나눠 놓는다. 띠 안의 빈칸은 무작위다.

    focus가 있으면 출발지에서 focus로 가는 접근로를 가로지른다. 지뢰는 적이 올 길에
    묻기 때문이다. 띠마다 max_fill만큼만 채워서 빈틈을 남긴다.
    """
    allowed = _open_cells(board, spawn, clearance)
    idx = np.flatnonzero(allowed)
    if count == 0 or idx.size == 0:
        return np.zeros((0, 2), dtype=np.int64)
    low, high = placement["bands"]
    n_bands = int(rng.integers(int(low), int(high) + 1))
    shares = np.full(n_bands, count // n_bands)
    shares[: count % n_bands] += 1

    h, w = board.shape
    reach = np.arange(-(h + w), h + w + 1)
    picked: list[np.ndarray] = []
    for share in shares.tolist():
        if focus is None:
            centre = np.unravel_index(rng.choice(idx), board.shape)
            angle = rng.uniform(0.0, np.pi)
        else:
            near, far = placement.get("approach_range", (0.35, 0.9))
            along = rng.uniform(float(near), float(far))
            dy, dx = focus[0] - spawn[0], focus[1] - spawn[1]
            centre = (spawn[0] + along * dy, spawn[1] + along * dx)
            jitter = np.deg2rad(float(placement.get("angle_jitter_deg", 20.0)))
            angle = np.arctan2(dy, dx) + np.pi / 2.0 + rng.normal(0.0, jitter)
        rr = np.rint(centre[0] + reach * np.sin(angle)).astype(np.int64)
        cc = np.rint(centre[1] + reach * np.cos(angle)).astype(np.int64)
        inside = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
        line = np.unique(np.stack([rr[inside], cc[inside]], axis=1), axis=0)
        line = line[allowed[line[:, 0], line[:, 1]]]
        if len(line):
            limit = int(len(line) * float(placement.get("max_fill", 1.0)))
            take = rng.choice(len(line), size=min(share, limit), replace=False)
            picked.append(line[take])
    if not picked:
        return np.zeros((0, 2), dtype=np.int64)
    return np.unique(np.concatenate(picked), axis=0)


def _chokepoint_bands(
    count: int,
    board: Board,
    placement: dict[str, Any],
    rng: np.random.Generator,
    focus: tuple[float, float],
    start_mask: np.ndarray,
) -> np.ndarray:
    """지형상 길목을 가로지르는 짧은 띠에 놓는다. 에이전트의 출발지는 모른다.

    띠 중심의 score_share는 길목 점수에 비례해서, 나머지는 균일 무작위로 뽑는다.
    """
    score, flow_y, flow_x = chokepoint_map(
        board, start_mask, focus, int(placement["samples"]), int(placement["rounds"]),
        float(placement["keep_out_m"]), rng,
    )
    h, w = board.shape
    low, high = placement["bands"]
    n_bands = int(rng.integers(int(low), int(high) + 1))
    shares = np.full(n_bands, count // n_bands)
    shares[: count % n_bands] += 1

    gap = board.cells_for(float(placement["min_gap_m"]))
    half = board.cells_for(float(placement["band_length_m"])) // 2
    jitter = np.deg2rad(float(placement.get("angle_jitter_deg", 20.0)))
    fill = float(placement.get("max_fill", 1.0))
    yy, xx = np.mgrid[0:h, 0:w]
    open_cells = board.passable.copy()
    picked: list[np.ndarray] = []
    for share in shares.tolist():
        weights = np.where(open_cells, score, 0.0)
        use_score = rng.random() < float(placement["score_share"])
        pool = np.flatnonzero(open_cells)
        if pool.size == 0:
            break
        if use_score and weights.sum() > 0.0:
            flat = rng.choice(weights.size, p=(weights / weights.sum()).ravel())
        else:
            flat = rng.choice(pool)
        cy, cx = np.unravel_index(flat, board.shape)

        window = (slice(max(0, cy - 2), cy + 3), slice(max(0, cx - 2), cx + 3))
        wy, wx = float(flow_y[window].sum()), float(flow_x[window].sum())
        heading = np.arctan2(wy, wx) if wy or wx else rng.uniform(0.0, np.pi)
        angle = heading + np.pi / 2.0 + rng.normal(0.0, jitter)

        reach = np.arange(-half, half + 1)
        rr = np.rint(cy + reach * np.sin(angle)).astype(np.int64)
        cc = np.rint(cx + reach * np.cos(angle)).astype(np.int64)
        inside = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
        line = np.unique(np.stack([rr[inside], cc[inside]], axis=1), axis=0)
        line = line[board.passable[line[:, 0], line[:, 1]]]
        if len(line):
            take = rng.choice(len(line), size=min(share, int(len(line) * fill)), replace=False)
            picked.append(line[take])
        open_cells &= (yy - cy) ** 2 + (xx - cx) ** 2 > gap * gap
    if not picked:
        return np.zeros((0, 2), dtype=np.int64)
    return np.unique(np.concatenate(picked), axis=0)


def _cross_section(walkable: np.ndarray, cell: Cell, widest: int) -> np.ndarray | None:
    """cell을 지나며 길을 가로지르는 칸들. 가로와 세로 중 짧은 쪽이다.

    양쪽 다 widest보다 길면 넓은 곳이라 None이다. 곧은 줄이라 대각선으로 빠져나갈 틈이 없다.
    """
    r, c = cell
    h, w = walkable.shape
    lines = []
    for dr, dc in ((1, 0), (0, 1)):
        run = [cell]
        for sign in (1, -1):
            y, x = r + sign * dr, c + sign * dc
            while 0 <= y < h and 0 <= x < w and walkable[y, x]:
                run.append((y, x))
                y, x = y + sign * dr, x + sign * dc
        lines.append(run)
    best = min(lines, key=len)
    if len(best) > widest:
        return None
    return np.array(best, dtype=np.int64)


def _street_cuts(count: int, board: Board, placement: dict[str, Any], maps: ScoreMaps, rng: np.random.Generator) -> np.ndarray:
    """길을 끝에서 끝까지 막는 더미. 더미 자리는 배치 점수로 고른다."""
    walkable = np.isin(board.terrain, (int(Terrain.ROAD), int(Terrain.ALLEY)))
    widest = board.cells_for(float(placement["max_width_m"]))
    picked = []
    for r, c in place_by_score(count, board, placement, maps, rng).tolist():
        if walkable[r, c]:
            line = _cross_section(walkable, (r, c), widest)
            if line is not None:
                picked.append(line)
    if not picked:
        return np.zeros((0, 2), dtype=np.int64)
    return np.unique(np.concatenate(picked), axis=0)


def _rooftops(count: int, board: Board, placement: dict[str, Any], rng: np.random.Generator) -> np.ndarray:
    """높은 건물의 벽 칸 위. 같은 건물에 몰리지 않게 간격을 둔다."""
    open_cells = (board.terrain == int(Terrain.WALL)) & (board.building_height_m >= float(placement["min_height_m"]))
    gap = board.cells_for(float(placement.get("min_gap_m", 0.0)))
    h, w = board.shape
    yy, xx = np.mgrid[0:h, 0:w]
    picked: list[tuple[int, int]] = []
    for _ in range(count):
        pool = np.flatnonzero(open_cells)
        if pool.size == 0:
            break
        r, c = np.unravel_index(int(rng.choice(pool)), board.shape)
        picked.append((int(r), int(c)))
        open_cells &= (yy - r) ** 2 + (xx - c) ** 2 > gap * gap
    return np.array(picked, dtype=np.int64).reshape(-1, 2)


def _inner_doors(count: int, board: Board, rng: np.random.Generator) -> np.ndarray:
    """건물 안의 문. 바깥으로 나가는 문은 고르지 않는다."""
    doors = board.terrain == int(Terrain.DOOR)
    if board.floors is not None:
        for cell in board.floors.exits:
            doors[cell] = False
    pool = np.flatnonzero(doors)
    count = min(count, pool.size)
    if count == 0:
        return np.zeros((0, 2), dtype=np.int64)
    chosen = rng.choice(pool, size=count, replace=False)
    return np.stack(np.unravel_index(chosen, board.shape), axis=1)


def _prior_map(
    cells: np.ndarray, shape: tuple[int, int], pcfg: dict[str, Any], rng: np.random.Generator
) -> np.ndarray:
    """틀릴 수 있는 사전 지도. 틀린 표시는 빠지거나 몇 칸 어긋난다."""
    prior = np.zeros(shape, dtype=np.float32)
    n = len(cells)
    if n == 0:
        return prior
    prob = float(pcfg["prior_prob"])
    wrong = rng.random(n) < float(pcfg["map_error_rate"])
    shifted = wrong & (rng.random(n) < float(pcfg.get("shift_share", 0.5)))
    reach = int(pcfg.get("shift_cells", 1))
    offset = rng.integers(-reach, reach + 1, (n, 2))
    offset[(offset == 0).all(axis=1), 0] = reach

    right = cells[~wrong]
    prior[right[:, 0], right[:, 1]] = prob
    moved = np.clip(cells[shifted] + offset[shifted], 0, np.array(shape) - 1)
    prior[moved[:, 0], moved[:, 1]] = prob
    return prior


def _place_points(
    raw: dict[str, Any],
    board: Board,
    spawn: Cell,
    clearance: int,
    rng: np.random.Generator,
    focus: tuple[float, float] | None,
    start_mask: np.ndarray | None = None,
    scores: ScoreMaps | None = None,
) -> np.ndarray:
    count = int(raw["count"]) if "count" in raw else _count_for(float(raw.get("count_per_km2", 0.0)), board)
    placement = raw.get("placement") or {"type": "scatter"}
    if placement["type"] == "doors":
        return _inner_doors(count, board, rng)
    if placement["type"] == "score":
        return place_by_score(count, board, placement, scores, rng)
    if placement["type"] == "street_cuts":
        return _street_cuts(count, board, placement, scores, rng)
    if placement["type"] == "rooftop":
        return _rooftops(count, board, placement, rng)
    if placement["type"] == "bands":
        return _bands(count, board, spawn, clearance, placement, rng, focus)
    if placement["type"] == "chokepoint_bands":
        return _chokepoint_bands(count, board, placement, rng, focus, start_mask)
    if placement["type"] == "scatter":
        return _scatter(count, board, spawn, clearance, rng)
    raise ValueError(f"알 수 없는 배치 방식: {placement['type']}")


def _count_for(density_per_km2: float, board: Board) -> int:
    h, w = board.shape
    return int(round(density_per_km2 * h * w * (board.cell_m / 1000.0) ** 2))


def build_layers(
    cfg: dict[str, Any],
    board: Board,
    spawn: Cell | None,
    streams: Streams,
    focus: tuple[float, float] | None = None,
    start_mask: np.ndarray | None = None,
) -> list[HazardLayer]:
    """focus는 에이전트가 향할 곳이다 (마지막 원의 중심이나 목표). 배치에만 쓴다.

    spawn이 None이면 출발지를 모르는 채로 깐다. start_mask는 출발할 수 있는 구역이다.
    """
    layers: list[HazardLayer] = []
    named: dict[str, HazardLayer] = {}
    scores: ScoreMaps | None = None
    tick_s = float(cfg.get("board", {}).get("tick_s", 0.0))
    forest_block = int(cfg.get("sight", {}).get("forest_block_cells", 2))
    gear = cfg.get("gear") or {}
    for raw in cfg.get("hazards") or []:
        spec = HazardSpec.from_config(raw)
        _check_supported(spec)
        if gear.get("worn") and spec.damage is Damage.CUMULATIVE:
            spec.damage_per_tick *= float(gear["field_damage_scale"])
        if spec.name in named:
            raise ValueError(f"위험 이름이 겹칩니다: {spec.name}")
        place_rng, evolve_rng = streams.hazard_rngs(spec.name)
        clearance = board.cells_for(float(raw.get("spawn_clearance_m", 0.0)))
        placement = raw.get("placement") or {}
        if placement.get("type") in ("score", "street_cuts") and scores is None:
            scores = ScoreMaps(board, cfg, focus, start_mask, streams.hazard_rngs("배치 점수 지도")[0])
        kind = _layer_kind(spec)
        if kind == "mine":
            cells = _place_points(raw, board, spawn, clearance, place_rng, focus, start_mask, scores)
            pcfg = raw.get("prior_map")
            prior = _prior_map(cells, board.shape, pcfg, place_rng) if pcfg else None
            layer: HazardLayer = PointLayer(spec, board, cells, prior)
        elif kind == "block":
            cells = _place_points(raw, board, spawn, clearance, place_rng, focus, start_mask, scores)
            layer = BlockLayer(spec, board, cells)
        elif kind == "enemy":
            cells = _place_points(raw, board, spawn, clearance, place_rng, focus, start_mask, scores)
            layer = EnemyLayer(spec, board, cells, evolve_rng, tick_s, forest_block)
        elif kind == "recon_drone":
            layer = ReconDroneLayer(spec, board, _count_for(float(raw["count_per_km2"]), board), evolve_rng, tick_s)
        elif kind == "attack_drone":
            layer = AttackDroneLayer(spec, named[raw["spotter"]], evolve_rng)
        elif kind == "shelling":
            layer = ShellingLayer(spec, named[raw["watch"]].truth, evolve_rng)
        elif kind == "collapse":
            cells = _place_points(raw, board, spawn, clearance, place_rng, focus, start_mask, scores)
            layer = CollapseLayer(spec, board, cells, named[raw["heat_from"]])
        else:
            # 작은 판에서 0개로 반올림되는 밀도는 min_sources로 최소 개수를 정한다
            count = max(int(raw.get("min_sources", 0)), _count_for(float(raw.get("sources_per_km2", 0.0)), board))
            if "sources" in raw:
                count = int(raw["sources"])
            if placement.get("type") == "score":
                sources = place_by_score(count, board, placement, scores, place_rng)
            elif placement.get("type") == "none":
                sources = np.zeros((0, 2), dtype=np.int64)
            else:
                sources = _scatter(count, board, spawn, clearance, place_rng)
            field_class = FireLayer if "burn" in raw else FieldLayer
            layer = field_class(spec, board, sources, evolve_rng)
            if raw.get("fed_by"):
                layer.feeder = named[raw["fed_by"]]
        layers.append(layer)
        named[spec.name] = layer
    return layers


def probe_kind(spec: HazardSpec) -> str:
    """이 위험을 살펴보는 범위. 보이는 위험은 시야 전체, 공중 위협은 탐지 거리 안 전부,
    나머지는 탐지 거리 안에서 시야가 닿는 칸이다."""
    if spec.visibility is Visibility.VISIBLE:
        return "view"
    return "air" if spec.viewer_height is ViewerHeight.AIR else "near"
