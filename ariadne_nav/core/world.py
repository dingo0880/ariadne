"""세계 상태와 틱 루프.

틱 순서: 위험 전개 → 에이전트 이동 → 피해 계산 → 탐지·믿음 갱신.
에이전트가 볼 수 있는 것은 public_view()로만 나간다. 관측과 비교 기준은 이것만 쓰고,
숨은 위험의 실제 값은 받지 않는다.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np

from ariadne_nav.core.board import Board, Cell, Terrain, step_need
from ariadne_nav.core.moves import MoveGraph
from ariadne_nav.core.pathing import plan_path
from ariadne_nav.core.rules import check_ratio_rule
from ariadne_nav.core.safezone import build_zone
from ariadne_nav.core.solver import Solver, State
from ariadne_nav.hazards.layers import BlockLayer, FieldLayer, PointLayer, build_layers, probe_kind
from ariadne_nav.hazards.model import Damage
from ariadne_nav.hazards.threats import EnemyLayer, ThreatLayer
from ariadne_nav.rng import make_streams
from ariadne_nav.sensing.los import Viewshed, disc_cells
from scipy import ndimage
from ariadne_nav.terrain.generator import generate_outdoor
from ariadne_nav.terrain.building import generate_building
from ariadne_nav.terrain.urban import generate_urban

log = logging.getLogger(__name__)

GENERATORS = {"outdoor": generate_outdoor, "urban": generate_urban, "building": generate_building}


class Outcome(Enum):
    RUNNING = "진행 중"
    SUCCESS = "성공"
    DEAD_INSTANT = "즉사 위험"
    DEAD_LETHAL = "확률적 치명 사망"
    DEAD_HAZARD = "누적 위험 사망"
    DEAD_ZONE = "원 밖 사망"
    ENDED_OUTSIDE = "원 밖에서 끝남"
    TIMEOUT = "시간 초과"
    ORACLE_UNSOLVABLE = "신도 불가능"


@dataclass
class TickEvents:
    damage: float = 0.0
    discovered: int = 0
    arrived: bool = False
    stage_up: bool = False


@dataclass
class PublicView:
    """에이전트가 아는 것 전부."""

    t: int
    stage: int
    num_stages: int
    pos: Cell
    hp: float
    max_hp: float
    time_left_frac: float
    point_prob: np.ndarray
    point_confirmed: np.ndarray
    field_estimate: np.ndarray
    damage_intensity: np.ndarray
    exposure: np.ndarray
    safe_now: np.ndarray
    safe_next: np.ndarray
    view: np.ndarray
    visited: np.ndarray
    goal: Cell | None
    deadline_ticks: int = 0
    threat_reach: np.ndarray | None = None
    gear: bool = False
    floor: int = 0
    sight_scale: float = 1.0
    speed_scale: float = 1.0
    warning_frac: float = 0.0
    # 확인한 잔해처럼 지도와 달리 막혀 있는 칸. 없으면 None이다.
    known_blocked: np.ndarray | None = None
    num_floors: int = 1

    def risk_map(self) -> np.ndarray:
        risk = np.maximum(self.point_prob, self.field_estimate)
        if self.threat_reach is not None:
            risk = np.maximum(risk, self.threat_reach)
            risk = np.maximum(risk, self.exposure)
        return risk


class World:
    def __init__(self, cfg: dict[str, Any], seed: int, hidden_seed: int | None = None):
        self.cfg = cfg
        self.seed = seed
        self.mode = cfg["mode"]
        self.max_hp = float(cfg["agent"]["max_hp"])
        self.spawn_tries = 1
        self.rerolls = 0

        rules = cfg.get("spawn")
        for attempt in range(int(rules["max_rerolls"]) if rules else 1):
            self._generate(seed, hidden_seed, attempt)
            if rules is None:
                self._place_hazards_after_spawn()
                break
            if self._place_spawn_by_rules(rules):
                break
            self.rerolls += 1
        else:
            raise RuntimeError(f"시드 {seed}: 출발지 규칙을 만족하는 판을 만들지 못했습니다")

        self.blocks = [layer for layer in self.layers if isinstance(layer, BlockLayer)]
        # 연기처럼 시야를 줄이는 퍼짐형. 서 있는 칸의 농도만큼 줄어든다.
        self.smoke = [layer for layer in self.layers if isinstance(layer, FieldLayer) and layer.spec.params.get("sight_loss")]
        self.sight_scale = 1.0
        # 에이전트가 아는 지도. 확인한 잔해만 막혀 있다.
        self.known_cost = self.board.move_cost
        self.known_blocked: np.ndarray | None = None

        self.rule_warnings = check_ratio_rule(cfg, self.zone, self.board.cell_m, [l.spec for l in self.layers])
        for warning in self.rule_warnings:
            log.warning("시드 %d: %s", seed, warning)

        sight = cfg["sight"]
        self.viewshed = Viewshed(
            self.board, float(sight["terrain_sight_m"]), float(sight["eye_height_m"]), int(sight["forest_block_cells"])
        )
        self.risk_weight = float(cfg["pathing"]["risk_weight"])
        self.hp = self.max_hp
        self.t = 0
        self.outcome = Outcome.RUNNING
        self.killer: str | None = None
        self.path: list[Cell] = []
        self.budget = 0.0
        self.visited = np.zeros(self.board.shape, dtype=bool)
        self.visited[self.pos] = True
        self.trail: list[Cell] = [self.pos]
        self.explored = np.zeros(self.board.shape, dtype=bool)
        self.view = np.zeros(self.board.shape, dtype=bool)
        self._sense()

    # 초기 배치 -----------------------------------------------------------------

    def _generate(self, seed: int, hidden_seed: int | None, attempt: int) -> None:
        self.streams = make_streams(seed, hidden_seed, attempt)
        make_board = GENERATORS[self.cfg["board"].get("generator", "outdoor")]
        self.board: Board = make_board(self.cfg, self.streams.terrain)
        gear = self.cfg.get("gear") or {}
        self.gear_on = bool(gear.get("worn"))
        self.speed_scale = float(gear["speed_scale"]) if self.gear_on else 1.0
        if self.gear_on:
            self.board.move_cost = self.board.move_cost / self.speed_scale
        self.zone = build_zone(self.cfg, self.board.shape, self.streams.zone)
        self.graph = MoveGraph(self.board.move_cost, self.board.blocked_steps, self.board.links)
        self.reachable = self.graph.largest_region(self.board.passable)
        self.max_ticks = int(self.cfg["max_ticks"])
        if self.zone.end_tick is not None:
            self.max_ticks = min(self.max_ticks, self.zone.end_tick)

    def _place_hazards_after_spawn(self) -> None:
        """출발지를 먼저 뽑고 그 출발지를 기준으로 위험을 깐다. 디버그 판의 방식이다."""
        self.pos = self._pick_spawn()
        self.goal = self._pick_goal() if self.mode == "goal" else None
        focus = self.goal if self.goal is not None else self.zone.final_center
        self.layers = build_layers(self.cfg, self.board, self.pos, self.streams, focus)

    def _building_start(self, rules: dict[str, Any]) -> np.ndarray:
        """건물 판의 목표와 출발 구역. 목표형이고 목표를 먼저 정한다."""
        plan = self.board.floors
        terrain = self.board.terrain
        rooms = self.reachable & (terrain == int(Terrain.FLOOR)) & ~plan.corridor
        exits = np.zeros(self.board.shape, dtype=bool)
        for cell in plan.exits:
            exits[cell] = self.reachable[cell]
        kind = self.cfg["goal"]["kind"]
        if kind == "exit":
            pool = np.flatnonzero(exits)
        elif kind == "top_room":
            # 출입문에서 먼 쪽 절반의 방 칸만 목표로 쓴다. 계단 바로 옆 방이면 통과할 게 없다.
            top = rooms & (plan.floor_of == plan.count - 1)
            entrances = [cell for cell in plan.exits if self.reachable[cell]]
            far = float(self.cfg["goal"].get("far_share", 0.5))
            if entrances and top.any():
                times = self.graph.times(self.board.move_cost, entrances)
                top &= times >= np.quantile(times[top], 1.0 - far)
            pool = np.flatnonzero(top)
        else:
            raise ValueError(f"알 수 없는 건물 목표: {kind}")
        r, c = np.unravel_index(self.streams.zone.choice(pool), self.board.shape)
        self.goal = (int(r), int(c))
        start = rules["start"]
        if start == "rooms":
            return rooms & (plan.floor_of >= int(rules.get("start_floor_min", 0)))
        if start == "entrance":
            return exits
        if start == "yard":
            return self.reachable & (plan.yard if plan.yard is not None else exits)
        raise ValueError(f"알 수 없는 건물 출발 구역: {start}")

    def _place_spawn_by_rules(self, rules: dict[str, Any]) -> bool:
        """위험을 먼저 깔고 계획서의 출발지 규칙으로 출발지를 고른다. 없으면 False."""
        h, w = self.board.shape
        yy, xx = np.mgrid[0:h, 0:w]
        low = self.board.cells_for(float(rules.get("min_goal_distance_m", 0.0)))
        if self.board.floors is not None:
            # 건물은 층을 옆으로 이어 붙여서 판 위의 거리가 실제 거리가 아니다. 층과 방으로 고른다.
            start_mask = self._building_start(rules)
            focus = self.goal
            distance = np.full(self.board.shape, np.inf)
            low = 0
            if not start_mask.any():
                return False
        elif self.mode == "goal":
            self.goal = self._pick_exit()
            focus = self.goal
            distance = np.hypot(yy - focus[0], xx - focus[1])
            high = self.board.cells_for(float(rules["max_goal_distance_m"]))
            start_mask = self.reachable & (distance >= low) & (distance <= high)
            if not start_mask.any():
                return False
        else:
            focus = self.zone.final_center
            if focus is None:
                raise NotImplementedError("생존형 판의 출발지 규칙은 원이 줄어드는 판만 지원합니다")
            self.goal = None
            start_mask = self.zone.current_mask(0)
            distance = np.hypot(yy - focus[0], xx - focus[1])
        self.layers = build_layers(self.cfg, self.board, None, self.streams, focus, start_mask)
        # 화재처럼 이미 한동안 번진 뒤에 시작하는 판. 위험은 에이전트와 무관하게 전개되므로
        # 시작 전에 미리 돌려도 신의 계산과 맞는다.
        for _ in range(int(self.cfg.get("hazard_warmup_ticks", 0))):
            for layer in self.layers:
                layer.evolve()

        region = self.reachable & start_mask & (distance >= low) & self._clear_of_hazards(rules)
        idx = np.flatnonzero(region)
        if idx.size == 0:
            return False

        judge = self._spawn_judge(rules)
        order = self.streams.agent.permutation(idx)[: int(rules["max_tries"])]
        for tries, flat in enumerate(order.tolist(), start=1):
            r, c = np.unravel_index(flat, self.board.shape)
            cell = (int(r), int(c))
            if judge is None or judge(cell):
                self.pos = cell
                self.spawn_tries = tries
                return True
        return False

    def _spawn_judge(self, rules: dict[str, Any]) -> Callable[[Cell], bool] | None:
        """출발 후보를 신이 살 수 있는지 판정하는 함수. 규칙에 없으면 None이다.

        학습 판 캐시(`ariadne_nav.rl.board_cache.ReplayWorld`)는 이 함수만 바꿔서 기록한 판정을
        재생한다. 신의 탐색은 위험을 복사해서 돌리므로 판정을 건너뛰어도 판은 같다.
        """
        if not rules.get("require_solvable"):
            return None
        solver = Solver(self.board, self.zone, self.layers, self.max_ticks, self.mode, self.goal, self.graph)
        return lambda cell: solver.solvable(State(0, cell, self.max_hp, 0.0))

    def _pick_exit(self) -> Cell:
        """목표형 판의 목표. 출구나 방어선이라 판 가장자리 근처에 둔다."""
        h, w = self.board.shape
        yy, xx = np.mgrid[0:h, 0:w]
        edge = np.minimum.reduce([yy, xx, h - 1 - yy, w - 1 - xx])
        margin = self.board.cells_for(float(self.cfg["goal"]["edge_margin_m"]))
        outdoors = ~np.isin(self.board.terrain, (int(Terrain.FLOOR), int(Terrain.DOOR)))
        idx = np.flatnonzero(self.reachable & outdoors & (edge <= margin))
        if idx.size == 0:
            idx = np.flatnonzero(self.reachable)
        r, c = np.unravel_index(self.streams.zone.choice(idx), self.board.shape)
        return int(r), int(c)

    def _clear_of_hazards(self, rules: dict[str, Any]) -> np.ndarray:
        """시작할 때 실제 위협 범위 밖인 칸."""
        danger = np.zeros(self.board.shape, dtype=bool)
        for layer in self.layers:
            danger |= layer.danger_now() if isinstance(layer, ThreatLayer) else layer.truth > 0
        if not danger.any():
            return np.ones(self.board.shape, dtype=bool)
        clearance = self.board.cells_for(float(rules["hazard_clearance_m"]))
        return ndimage.distance_transform_edt(~danger) > clearance

    def _pick_spawn(self) -> Cell:
        region = self.reachable & self.zone.current_mask(0)
        idx = np.flatnonzero(region)
        if idx.size == 0:
            idx = np.flatnonzero(self.reachable)
        if idx.size == 0:
            raise ValueError("이 판에는 통행 가능한 칸이 없습니다")
        r, c = np.unravel_index(self.streams.agent.choice(idx), self.board.shape)
        return int(r), int(c)

    def _pick_goal(self) -> Cell:
        h, w = self.board.shape
        yy, xx = np.mgrid[0:h, 0:w]
        dist = np.hypot(yy - self.pos[0], xx - self.pos[1])
        need = self.board.cells_for(float(self.cfg.get("goal", {}).get("min_distance_m", 0.0)))
        idx = np.flatnonzero(self.reachable & (dist >= need))
        if idx.size == 0:
            idx = np.flatnonzero(self.reachable)
        r, c = np.unravel_index(self.streams.agent.choice(idx), self.board.shape)
        return int(r), int(c)

    # 에이전트에게 공개되는 정보 ---------------------------------------------------

    def public_view(self) -> PublicView:
        shape = self.board.shape
        point_prob = np.zeros(shape, dtype=np.float32)
        confirmed = np.zeros(shape, dtype=bool)
        estimate = np.zeros(shape, dtype=np.float32)
        intensity = np.zeros(shape, dtype=np.float32)
        exposure = np.zeros(shape, dtype=np.float32)
        reach = np.zeros(shape, dtype=np.float32)
        norm = float(self.cfg["obs"]["max_damage_per_tick"])
        for layer in self.layers:
            if isinstance(layer, BlockLayer):
                continue
            if isinstance(layer, ThreatLayer):
                if layer.belief is not None:
                    point_prob = np.maximum(point_prob, layer.belief.prob)
                    confirmed |= layer.belief.confirmed
                    reach = np.maximum(reach, layer.belief.reach)
            elif isinstance(layer, PointLayer):
                point_prob = np.maximum(point_prob, layer.belief.prob)
                confirmed |= layer.belief.confirmed
            elif layer.spec.damage is Damage.MODIFIER:
                exposure = np.maximum(exposure, layer.belief.estimate)
            else:
                estimate = np.maximum(estimate, layer.belief.estimate)
                # 실제 피해는 위험마다 더해지므로 관측도 더한다
                intensity = intensity + layer.belief.estimate * layer.spec.damage_per_tick / norm
        return PublicView(
            t=self.t,
            stage=self.zone.stage(self.t),
            num_stages=self.zone.num_stages,
            pos=self.pos,
            hp=self.hp,
            max_hp=self.max_hp,
            time_left_frac=max(0.0, 1.0 - self.t / self.max_ticks),
            point_prob=point_prob,
            point_confirmed=confirmed,
            field_estimate=estimate,
            damage_intensity=np.clip(intensity, 0.0, 1.0),
            exposure=exposure,
            safe_now=self.zone.current_mask(self.t),
            safe_next=self.zone.next_mask(self.t),
            view=self.view,
            visited=self.visited,
            goal=self.goal,
            deadline_ticks=self._deadline_ticks(),
            threat_reach=reach,
            gear=self.gear_on,
            speed_scale=self.speed_scale,
            known_blocked=self.known_blocked,
            floor=self.board.floors.floor(self.pos) if self.board.floors is not None else 0,
            num_floors=self.board.floors.count if self.board.floors is not None else 1,
            sight_scale=self.sight_scale,
        )

    def _deadline_ticks(self) -> int:
        """다음 안전구역이 현재 구역이 될 때까지 남은 틱. 공개된 일정이다."""
        left = self.max_ticks - self.t
        until = self.zone.ticks_to_next(self.t)
        return left if until is None else min(left, until)

    # 행동 -----------------------------------------------------------------------

    def set_subgoal(self, target: Cell) -> None:
        """알려진 정보만으로 target까지 길을 잡는다."""
        risk = self.public_view().risk_map()
        self.set_path(plan_path(self.known_cost, self.pos, target, risk, self.risk_weight, self.graph))

    def set_path(self, path: list[Cell]) -> None:
        """새 경로로 바꾼다. 같은 칸으로 가던 중이면 쌓은 여유가 그대로 남는다.

        걸음 도중에 다른 칸으로 틀면 쌓은 여유를 잃는다. 제자리에 서 있던 것과 같다.
        걸음을 막 마친 때라면 다음 걸음으로 이어지는 소수 여유는 어느 방향이든 남는다.
        """
        before = self.path[0] if self.path else None
        after = path[0] if path else None
        if self.budget >= 1.0 and before != after:
            self.budget = 0.0
        self.path = path

    # 틱 -------------------------------------------------------------------------

    def tick(self) -> TickEvents:
        if self.outcome is not Outcome.RUNNING:
            raise RuntimeError("이미 끝난 판입니다")
        events = TickEvents()
        stage_before = self.zone.stage(self.t)

        for layer in self.layers:
            layer.evolve()
        self.t += 1

        events.arrived = self._move_agent()
        events.damage = self._apply_damage()
        events.discovered = self._sense()
        events.stage_up = self.zone.stage(self.t) > stage_before

        if self.outcome is Outcome.RUNNING:
            self._check_end()
        return events

    def _move_agent(self) -> bool:
        """이번 틱에 쓸 수 있는 시간만큼 경로를 따라간다. 도착하면 True."""
        if not self.path:
            self.budget = 0.0
            return False
        self.budget += 1.0
        moved = False
        while self.path:
            nxt = self.path[0]
            if any(block.truth[nxt] for block in self.blocks):
                # 막힌 칸 앞에서 멈춘다. 쌓은 여유는 없어진다.
                self.path = []
                self.budget = 0.0
                return False
            diagonal = nxt[0] != self.pos[0] and nxt[1] != self.pos[1]
            need = float(step_need(self.board.move_cost[nxt], diagonal))
            if self.budget < need:
                break
            self.budget -= need
            self.pos = nxt
            self.path.pop(0)
            self.visited[nxt] = True
            self.trail.append(nxt)
            moved = True
        return moved and not self.path

    def _apply_damage(self) -> float:
        total = 0.0
        zone_hit = 0.0
        if not self.zone.current_mask(self.t)[self.pos]:
            zone_hit = self.zone.outside_damage(self.t)
            total += zone_hit
        for layer in self.layers:
            if isinstance(layer, ThreatLayer):
                if layer.hits(self.pos) and self.outcome is Outcome.RUNNING:
                    self.hp = 0.0
                    self.outcome = Outcome.DEAD_LETHAL
                    self.killer = layer.spec.name
            elif isinstance(layer, PointLayer):
                if layer.touched(self.pos):
                    self.hp = 0.0
                    self.outcome = Outcome.DEAD_INSTANT
                    self.killer = layer.spec.name
            elif isinstance(layer, FieldLayer) and layer.spec.damage is Damage.CUMULATIVE:
                total += layer.concentration(self.pos) * layer.spec.damage_per_tick
        if self.outcome is Outcome.RUNNING:
            self.hp -= total
            if self.hp <= 0.0:
                self.hp = 0.0
                self.outcome = Outcome.DEAD_ZONE if zone_hit >= total - zone_hit else Outcome.DEAD_HAZARD
        return total

    def _sense(self) -> int:
        self.view, shielded = self.viewshed.compute_split(self.pos)
        if self.smoke:
            loss = sum(float(l.spec.params["sight_loss"]) * l.concentration(self.pos) for l in self.smoke)
            floor = min(float(l.spec.params.get("sight_min", 0.2)) for l in self.smoke)
            self.sight_scale = max(floor, 1.0 - loss)
            if self.sight_scale < 1.0:
                h, w = self.board.shape
                yy, xx = np.ogrid[0:h, 0:w]
                radius = self.viewshed.radius * self.sight_scale
                self.view &= (yy - self.pos[0]) ** 2 + (xx - self.pos[1]) ** 2 <= radius * radius
        self.explored |= self.view
        view_rr, view_cc = np.nonzero(self.view)
        discovered = 0
        rng = self.streams.sensing
        for layer in self.layers:
            if isinstance(layer, ThreatLayer) and layer.belief is None:
                continue
            kind = probe_kind(layer.spec)
            if kind == "view":
                discovered += layer.sense(view_rr, view_cc, rng)
            else:
                rr, cc = disc_cells(self.board.shape, self.pos, layer.detect_radius)
                if kind == "near":
                    keep = self.view[rr, cc]
                    rr, cc = rr[keep], cc[keep]
                if isinstance(layer, EnemyLayer) and self.viewshed.any_low:
                    # 낮은 가구나 창문 뒤의 적은 잘 안 보인다
                    discovered += layer.sense(rr, cc, rng, shielded[rr, cc])
                else:
                    discovered += layer.sense(rr, cc, rng)
            if isinstance(layer, ThreatLayer):
                layer.hear(self.pos, rng)
            if (
                type(layer) is PointLayer
                and layer.spec.damage is Damage.INSTANT_DEATH
                and self.outcome is Outcome.RUNNING
            ):
                layer.belief.clear(self.pos)
        if self.blocks and discovered:
            self._update_known_map()
        return discovered

    def _update_known_map(self) -> None:
        known = np.logical_or.reduce([block.known for block in self.blocks])
        if known.any():
            self.known_blocked = known
            self.known_cost = np.where(known, np.inf, self.board.move_cost)

    def _check_end(self) -> None:
        if self.mode == "goal" and self.pos == self.goal:
            self.outcome = Outcome.SUCCESS
        elif self.t >= self.max_ticks:
            if self.mode == "goal":
                self.outcome = Outcome.TIMEOUT
            elif self.zone.current_mask(self.t)[self.pos]:
                self.outcome = Outcome.SUCCESS
            else:
                self.outcome = Outcome.ENDED_OUTSIDE

    @property
    def done(self) -> bool:
        return self.outcome is not Outcome.RUNNING
