"""시간을 펼친 탐색. 숨은 위협의 위치와 위험 전개를 모두 안다.

신(Oracle)과 맵 생성의 출발지 검사가 쓴다. 에이전트 관측에는 절대 넣지 않는다.

상태는 (틱, 칸, 이동 여유)이고 상태마다 가장 높은 체력을 남긴다. 체력은 많을수록 항상
좋으므로 이 값 하나면 충분하다. 이동 여유는 1/4틱 단위라 칸마다 네 값뿐이다. 그래서 전체
탐색은 근사가 아니라 정확한 답이다. 여유가 많다고 항상 좋은 것은 아니어서(일찍 도착하면
위험할 수 있고 기다리면 여유를 잃는다) 여유끼리는 서로 비교해서 버리지 않는다.

이동 규칙은 World와 똑같다. 틱마다 1씩 쌓인 여유로 다음 칸의 비용을 내고, 남은 소수는 다음
걸음으로 이어지며, 제자리에 서면 0이 된다. 걸음 도중에 방향을 바꾸면 쌓은 여유를 잃으므로
제자리에 서 있던 것과 같다.

적과 드론은 에이전트와 무관한 난수로 전개되므로, 틱마다 위험한 칸을 미리 표로 만든다.
그 칸의 피해는 LETHAL로 두어 누적 피해와 같은 표로 계산한다.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from ariadne_nav.core.board import DIRS, TICK_STEPS, Board, Cell, Terrain, step_need
from ariadne_nav.core.moves import MoveGraph
from ariadne_nav.core.safezone import SafeZoneSchedule
from ariadne_nav.hazards.layers import BlockLayer, FieldLayer, HazardLayer, PointLayer
from ariadne_nav.hazards.model import Damage
from ariadne_nav.hazards.threats import ThreatLayer

__all__ = ["DIRS", "LETHAL", "WAIT_WINDOW", "Plan", "Solver", "State"]

LETHAL = 1e6
# 목표형 판의 빠른 탐색: 칸에 처음 닿은 뒤 이만큼의 틱까지만 그 칸의 상태를 남긴다.
# 길을 찾으면 그 길은 진짜 길이다. 못 찾으면 전체 탐색으로 다시 확인한다.
WAIT_WINDOW = 16


@dataclass(frozen=True)
class State:
    """budget이 1 이상이면 heading 칸으로 가는 걸음 도중이다."""

    t: int
    pos: Cell
    hp: float
    budget: float = 0.0
    heading: Cell | None = None


@dataclass
class Plan:
    """틱마다 어느 칸으로 갈지. 값이 None이면 제자리다."""

    moves: dict[int, Cell | None]
    final_hp: float


class _Tick:
    """한 틱의 표. 상태 번호는 칸 번호 × TICK_STEPS + 여유 단계다."""

    def __init__(self, size: int, parents: bool):
        self.hp = np.full(size, -np.inf)
        self.parent = np.full(size, -1, dtype=np.int32) if parents else None
        self.delta = np.zeros(size, dtype=np.int16) if parents else None

    def push(self, states: np.ndarray, hp: np.ndarray, parent: np.ndarray, delta: int) -> None:
        """states에 같은 번호가 없을 때만 쓴다."""
        better = hp > self.hp[states]
        chosen = states[better]
        self.hp[chosen] = hp[better]
        if self.parent is not None:
            self.parent[chosen] = parent[better]
            self.delta[chosen] = delta


class Solver:
    def __init__(
        self,
        board: Board,
        zone: SafeZoneSchedule,
        layers: list[HazardLayer],
        horizon: int,
        mode: str,
        goal: Cell | None,
        graph: MoveGraph | None = None,
    ):
        # 위험 전개를 미리 돌려 보므로 원본을 건드리지 않게 복사한다
        layers = copy.deepcopy(layers)
        self.shape = board.shape
        h, w = board.shape
        self.n = h * w
        self.width = w
        self.horizon = horizon
        self.mode = mode
        self.goal = goal

        lethal = np.zeros(board.shape, dtype=bool)
        fields: list[FieldLayer] = []
        threats: list[ThreatLayer] = []
        for layer in layers:
            if isinstance(layer, PointLayer):
                if layer.spec.damage is not Damage.INSTANT_DEATH:
                    raise NotImplementedError(f"신이 아직 풀지 못하는 위험: {layer.spec.name}")
                lethal |= layer.truth
            elif isinstance(layer, BlockLayer):
                # 들어갈 수 없는 칸이라 지뢰 칸과 같이 다룬다. 신은 처음부터 안다.
                lethal |= layer.truth
            elif isinstance(layer, ThreatLayer):
                threats.append(layer)
            elif layer.spec.damage is Damage.CUMULATIVE:
                fields.append(layer)

        # cum[t, 칸]: World의 시각이 1부터 t까지 되는 틱마다 그 칸에 있었을 때의 피해 합
        T = self.horizon
        self.cum = np.zeros((T + 1, self.n))
        running = np.zeros(self.n)
        for t in range(1, T + 1):
            for layer in layers:
                layer.evolve()
            hit = np.zeros(board.shape)
            hit[~zone.current_mask(t)] = zone.outside_damage(t)
            for field in fields:
                hit = hit + field.truth * field.spec.damage_per_tick
            row = hit.ravel()
            for threat in threats:
                row[threat.strike_cells()] = LETHAL
            running = running + row
            self.cum[t] = running
        self.final_safe = zone.current_mask(T).ravel().copy()
        self.lethal = lethal.ravel()
        self.board_cost = board.move_cost.astype(np.float64)
        self.graph = graph or MoveGraph(self.board_cost, board.blocked_steps, board.links)
        self.moves = self._move_table(self.board_cost, lethal, board.blocked_steps)
        self.moves += self._link_table(self.board_cost, lethal, board)
        self._to_goal: np.ndarray | None = None

    def _move_table(
        self, cost: np.ndarray, lethal: np.ndarray, blocked: np.ndarray | None
    ) -> list[tuple[np.ndarray, np.ndarray, int]]:
        """방향마다 (칸별 필요 틱을 1/4틱으로 센 값, 갈 수 있는지, 칸 번호 차이)."""
        h, w = self.shape
        passable = np.isfinite(cost)
        table = []
        for i, (dr, dc) in enumerate(DIRS):
            src_r = slice(max(0, -dr), h - max(0, dr))
            src_c = slice(max(0, -dc), w - max(0, dc))
            dst_r = slice(max(0, dr), h - max(0, -dr))
            dst_c = slice(max(0, dc), w - max(0, -dc))
            need = np.zeros((h, w), dtype=np.int64)
            ok = np.zeros((h, w), dtype=bool)
            ok[src_r, src_c] = passable[src_r, src_c] & passable[dst_r, dst_c] & ~lethal[dst_r, dst_c]
            if dr and dc:
                # 벽 모서리를 대각선으로 스치는 이동은 없다
                side_a = np.zeros((h, w), dtype=bool)
                side_b = np.zeros((h, w), dtype=bool)
                side_a[src_r, src_c] = passable[dst_r, src_c]
                side_b[src_r, src_c] = passable[src_r, dst_c]
                ok &= side_a & side_b
            if blocked is not None:
                ok &= ~blocked[i]
            finite = np.where(np.isfinite(cost[dst_r, dst_c]), cost[dst_r, dst_c], 1.0)
            need[src_r, src_c] = np.rint(step_need(finite, bool(dr and dc)) * TICK_STEPS).astype(np.int64)
            table.append((need.ravel(), ok.ravel(), dr * w + dc))
        return table

    def _link_table(self, cost: np.ndarray, lethal: np.ndarray, board: Board) -> list[tuple[np.ndarray, np.ndarray, int]]:
        """계단 걸음. 위층과 아래층은 칸 번호 차이가 일정해서 방향 두 개로 다룬다."""
        links = board.links
        if links is None or not len(links):
            return []
        offsets = np.unique(links[:, 1] - links[:, 0])
        if offsets.size != 1:
            raise ValueError("계단은 모든 층에서 같은 자리에 있어야 합니다")
        offset = int(offsets[0])
        flat_cost = cost.ravel()
        passable = np.isfinite(flat_cost)
        dead = lethal.ravel()
        table = []
        for src, dst, step in ((links[:, 0], links[:, 1], offset), (links[:, 1], links[:, 0], -offset)):
            ok = np.zeros(self.n, dtype=bool)
            ok[src] = passable[src] & passable[dst] & ~dead[dst]
            need = np.zeros(self.n, dtype=np.int64)
            finite = np.where(np.isfinite(flat_cost[dst]), flat_cost[dst], 1.0)
            need[src] = np.rint(step_need(finite, False) * TICK_STEPS).astype(np.int64)
            table.append((need, ok, step))
        return table

    # 탐색 ------------------------------------------------------------------------

    def _index(self, cell: Cell) -> int:
        return cell[0] * self.width + cell[1]

    def _seed(self, state: State, tick_at) -> None:
        """시작 상태를 표에 넣는다. 걸음 도중이면 마저 가거나 멈춰 서는 길만 있다."""
        Q = TICK_STEPS
        cell = self._index(state.pos)
        none = np.array([-1])
        if state.budget < 1.0:
            level = min(int(round(state.budget * Q)), Q - 1)
            tick_at(state.t).push(np.array([cell * Q + level]), np.array([state.hp]), none, 0)
            return
        tick_at(state.t).push(np.array([cell * Q]), np.array([state.hp]), none, 0)
        base = self.cum[state.t, cell]
        for need_all, ok, offset in self.moves:
            target = cell + offset
            if not ok[cell] or (state.heading is not None and target != self._index(state.heading)):
                continue
            need = need_all[cell] / Q
            if need <= state.budget:
                continue
            d = max(int(np.ceil(need - state.budget)), 1)
            arrive = state.t + d
            if arrive > self.horizon:
                continue
            landed = self.cum[arrive, target] - self.cum[arrive - 1, target]
            hp = state.hp - (self.cum[arrive - 1, cell] - base) - landed
            if hp > 0.0:
                left = min(int(round((state.budget + d - need) * Q)), Q - 1)
                tick_at(arrive).push(np.array([target * Q + left]), np.array([hp]), none, 0)

    def _search(
        self, state: State, keep_parents: bool, window: int | None = None
    ) -> tuple[int, int, float, dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]] | None:
        """살아남는 길을 찾는다. (끝 틱, 끝 상태, 체력, 틱별 기록)을 돌려준다."""
        T = self.horizon
        Q = TICK_STEPS
        size = self.n * Q
        ticks: dict[int, _Tick] = {}
        history: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        first = np.full(self.n, np.iinfo(np.int32).max, dtype=np.int64)

        def tick_at(t: int) -> _Tick:
            if t not in ticks:
                ticks[t] = _Tick(size, keep_parents)
            return ticks[t]

        self._seed(state, tick_at)
        goal = None if self.goal is None else self._index(self.goal)
        for t in range(state.t, T + 1):
            table = ticks.pop(t, None)
            if table is None:
                continue
            alive = np.flatnonzero(table.hp > 0.0)
            if keep_parents:
                history[t] = (alive, table.parent[alive], table.delta[alive])
            found = self._terminal(table.hp, t, goal)
            if found is not None:
                return (t, *found, history)
            if t == T or alive.size == 0:
                continue
            if window is not None:
                cells = alive // Q
                first[cells] = np.minimum(first[cells], t)
                alive = alive[t - first[cells] <= window]
            self._expand(t, alive, table.hp[alive], tick_at)
        return None

    def _terminal(self, hp: np.ndarray, t: int, goal: int | None) -> tuple[int, float] | None:
        Q = TICK_STEPS
        if goal is not None:
            values = hp[goal * Q : (goal + 1) * Q]
            best = int(values.argmax())
            return (goal * Q + best, float(values[best])) if values[best] > 0.0 else None
        if t != self.horizon:
            return None
        safe = np.where(np.repeat(self.final_safe, Q), hp, -np.inf)
        best = int(safe.argmax())
        return (best, float(safe[best])) if safe[best] > 0.0 else None

    def _expand(self, t: int, states: np.ndarray, hp: np.ndarray, tick_at) -> None:
        T = self.horizon
        Q = TICK_STEPS
        cells = states // Q
        levels = states % Q
        base = self.cum[t, cells]

        # 제자리면 여유가 0이 된다. 여유만 다른 상태들이 한 상태로 모이므로 큰 값이 남게 한다
        stay = hp - (self.cum[t + 1, cells] - base)
        keep = np.flatnonzero(stay > 0.0)
        if keep.size:
            # 체력 내림차순으로 정렬해 칸마다 첫 번째가 가장 큰 값이다
            keep = keep[np.argsort(-stay[keep], kind="stable")]
            unique, first = np.unique(cells[keep], return_index=True)
            best = keep[first]
            tick_at(t + 1).push(unique * Q, stay[best], states[best], 1)

        for need_all, ok, offset in self.moves:
            mask = ok[cells]
            if not mask.any():
                continue
            c, h, lv, st, bs = cells[mask], hp[mask], levels[mask], states[mask], base[mask]
            need = need_all[c]
            ticks = np.maximum((need - lv + Q - 1) // Q, 1)
            for d in np.unique(ticks).tolist():
                arrive = t + d
                if arrive > T:
                    continue
                q = ticks == d
                source = c[q]
                goal_cell = source + offset
                landed = self.cum[arrive, goal_cell] - self.cum[arrive - 1, goal_cell]
                new_hp = h[q] - (self.cum[arrive - 1, source] - bs[q]) - landed
                alive = new_hp > 0.0
                if alive.any():
                    left = lv[q] + d * Q - need[q]
                    tick_at(arrive).push((goal_cell * Q + left)[alive], new_hp[alive], st[q][alive], d)

    # 공개 함수 ---------------------------------------------------------------------

    def _quick_walk(self, state: State) -> bool:
        """위험을 평균 내어 피한 길 하나를 걸어 본다. 살아서 닿으면 답은 '있다'다."""
        if state.budget >= 1.0:
            return False
        cost = np.where(self.lethal, np.inf, self.board_cost.ravel()).reshape(self.shape)
        if not np.isfinite(cost[state.pos]):
            return False
        ticks = max(self.horizon - state.t, 1)
        ahead = (self.cum[self.horizon] - self.cum[state.t]) / ticks
        risk = np.minimum(ahead, 1.0).reshape(self.shape)
        path = self.graph.path(cost + 30.0 * risk, state.pos, self.goal)
        if not path and state.pos != self.goal:
            return False
        return self.walk(state, path) is not None

    def _connected_to_goal(self, cell: Cell) -> bool:
        """시간을 빼고 봐도 목표까지 이어지는가. 끊긴 칸은 전체 탐색 없이 답을 낸다."""
        if self._to_goal is None:
            cost = np.where(self.lethal, np.inf, self.board_cost.ravel()).reshape(self.shape)
            self._to_goal = self.graph.times(cost, self.goal, reverse=True)
        return bool(np.isfinite(self._to_goal[cell]))

    def solvable(self, state: State) -> bool:
        """이 상태에서 살아남는 길이 있는가. 없다는 답은 전체 탐색만 낸다."""
        if self.goal is not None:
            if not self._connected_to_goal(state.pos):
                return False
            if self._quick_walk(state) or self._search(state, False, WAIT_WINDOW) is not None:
                return True
        return self._search(state, keep_parents=False) is not None

    def plan(self, state: State) -> Plan | None:
        found = self._search(state, True, WAIT_WINDOW) if self.goal is not None else None
        if found is None:
            found = self._search(state, keep_parents=True)
        if found is None:
            return None
        Q = TICK_STEPS
        t, at, hp, history = found
        moves: dict[int, Cell | None] = {}
        while True:
            alive, parent, delta = history[t]
            i = int(np.searchsorted(alive, at))
            before = int(parent[i])
            if before < 0:
                break
            prev_t = t - int(delta[i])
            cell, prev_cell = at // Q, before // Q
            target = None if prev_cell == cell else divmod(cell, self.width)
            for tick in range(prev_t, t):
                moves[tick] = target
            t, at = prev_t, before
        return Plan(moves, hp)

    def has_detour(self, state: State, plan: Plan, radius: int = 3) -> bool:
        """신의 길 가운데 삼분의 일을 막아도 살아서 가는 다른 길이 있는가.

        고를 길이 정말 있는 판인지 보는 검사다. 빠른 탐색만 쓰므로 없다는 답은 하한이다.
        """
        cells = [cell for _, cell in sorted(plan.moves.items()) if cell is not None]
        if len(cells) < 3:
            return True
        middle = np.array(cells[len(cells) // 3 : 2 * len(cells) // 3])
        blocked = np.zeros(self.shape, dtype=bool)
        blocked[middle[:, 0], middle[:, 1]] = True
        keep_clear = np.zeros(self.shape, dtype=bool)
        keep_clear[state.pos] = True
        if self.goal is not None:
            keep_clear[self.goal] = True
        blocked = ndimage.binary_dilation(blocked, iterations=radius) & ~keep_clear
        index = np.flatnonzero(blocked)
        saved = self.cum[:, index].copy()
        self.cum[:, index] += np.arange(self.horizon + 1, dtype=np.float64)[:, None] * LETHAL
        found = self._search(state, False, WAIT_WINDOW) is not None
        self.cum[:, index] = saved
        return found

    def has_stair_detour(self, state: State, plan: Plan, board: Board) -> bool | None:
        """건물 판: 신이 쓴 계단실을 모든 층에서 막아도 살아서 가는 다른 길이 있는가.

        건물은 출발 방과 목표 방의 문이 하나뿐인 경우가 많아서, 길 가운데를 막는 검사는 그 문을
        막아 거의 늘 실패한다. 층 사이에 고를 길이 있는지는 이 검사로 본다. 계단을 안 쓰면 None.
        """
        plan_floors = board.floors
        stairs = board.terrain == int(Terrain.STAIRS)
        level, rows, cols = plan_floors.local(*np.nonzero(stairs))
        local = np.zeros((plan_floors.rows, plan_floors.width), dtype=bool)
        local[rows, cols] = True
        wells, _ = ndimage.label(local)
        well_of = np.zeros(self.shape, dtype=np.int64)
        well_of[np.nonzero(stairs)] = wells[rows, cols]
        used = {int(well_of[cell]) for _, cell in plan.moves.items() if cell is not None and well_of[cell]}
        if not used:
            return None
        blocked = np.isin(well_of, list(used)) & stairs
        index = np.flatnonzero(blocked)
        saved = self.cum[:, index].copy()
        self.cum[:, index] += np.arange(self.horizon + 1, dtype=np.float64)[:, None] * LETHAL
        found = self._search(state, False, WAIT_WINDOW) is not None or self._search(state, False) is not None
        self.cum[:, index] = saved
        return found

    def first_dead_tick(self, trace: list[State]) -> int | None:
        """막다른 상태에 처음 들어간 틱. 들어간 적이 없으면 None.

        판정이 정확하므로 한번 들어가면 나올 수 없다. 그래서 이진 탐색으로 찾는다.
        """
        if not trace or self.solvable(trace[-1]):
            return None
        if not self.solvable(trace[0]):
            return trace[0].t
        low, high = 0, len(trace) - 1
        while high - low > 1:
            mid = (low + high) // 2
            if self.solvable(trace[mid]):
                low = mid
            else:
                high = mid
        return trace[high].t

    def walk(self, state: State, path: list[Cell]) -> State | None:
        """이 경로를 그대로 걸은 뒤의 상태. 도중에 죽으면 None."""
        t, pos, hp, budget = state.t, state.pos, state.hp, state.budget
        for cell in path:
            index = self._index(cell)
            here = self._index(pos)
            if self.lethal[index]:
                return None
            need = self._need(index, cell[0] != pos[0] and cell[1] != pos[1])
            d = max(int(np.ceil(need - budget)), 1)
            arrive = t + d
            if arrive > self.horizon:
                return None
            landed = float(self.cum[arrive, index] - self.cum[arrive - 1, index])
            hp -= float(self.cum[arrive - 1, here] - self.cum[t, here]) + landed
            if hp <= 0.0:
                return None
            t, pos, budget = arrive, cell, budget + d - need
        return State(t, pos, hp, budget)

    def advance(self, state: State, path: list[Cell], ticks: int) -> State | None:
        """World와 똑같이 최대 ticks틱만 가 본다. 경로가 끝나거나 판이 끝나면 멈춘다.

        새 경로로 바꾸는 규칙도 World.set_path와 같다: 걸음 도중(budget 1 이상)에 다른 칸으로
        틀거나 서면 쌓은 여유를 잃는다.
        """
        t, pos, hp, budget = state.t, state.pos, state.hp, state.budget
        path = list(path)
        if budget >= 1.0 and (path[0] if path else None) != state.heading:
            budget = 0.0
        walking = bool(path)
        for _ in range(ticks):
            if t >= self.horizon or (self.goal is not None and pos == self.goal):
                break
            t += 1
            if path:
                budget += 1.0
                while path:
                    nxt = path[0]
                    need = self._need(self._index(nxt), nxt[0] != pos[0] and nxt[1] != pos[1])
                    if budget < need:
                        break
                    budget -= need
                    pos = nxt
                    path.pop(0)
                    if self.lethal[self._index(pos)]:
                        return None
            else:
                budget = 0.0
            here = self._index(pos)
            hp -= float(self.cum[t, here] - self.cum[t - 1, here])
            if hp <= 0.0:
                return None
            if walking and not path:
                break
        return State(t, pos, hp, budget, path[0] if path else None)

    def _need(self, index: int, diagonal: bool) -> float:
        return float(step_need(self.board_cost.ravel()[index], diagonal))
