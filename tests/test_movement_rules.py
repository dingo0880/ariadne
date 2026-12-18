"""걷기 규칙 대조 (통합 테스트).

같은 걷기 규칙이 여러 곳에 따로 적혀 있다: 실제 판(World.set_path·_move_agent), 신의 모의 걷기
(Solver.advance, 위험 필터 점검이 씀), 신의 경로 재생(Solver.walk). R06처럼 한 곳만 규칙이
빠지면 단위 테스트는 통과해도 결과가 어긋난다. 그래서 실제 판(야외·도시·건물 계단)에서 무작위로
고른 상황마다 세 곳이 같은 결과를 내는지 본다. 걷는 도중 같은 쪽으로 가기·틀기·서기, 대각선,
계단을 모두 섞는다.
"""

import numpy as np
import pytest

from ariadne_nav.config import load_config
from ariadne_nav.core.board import step_need
from ariadne_nav.core.solver import Solver, State
from ariadne_nav.core.world import Outcome, World

QUIET = {"hazards": [], "spawn": None}
BOARDS = [("retreat", 3), ("urban", 4), ("cqb", 5), ("fire", 6)]
CASES = 60
REPLAN = 8


def _quiet_world(scenario: str, seed: int) -> World:
    world = World(load_config(scenario, QUIET), seed)
    world.layers, world.blocks = [], []
    return world


def _need(world: World, here, nxt) -> float:
    return float(step_need(world.board.move_cost[nxt], nxt[0] != here[0] and nxt[1] != here[1]))


def _cases(world: World, rng: np.random.Generator):
    """(출발 칸, 걷던 길, 새 길, 쌓은 여유, 틱 수). 새 길은 같은 쪽·다른 목표·서기를 섞는다."""
    cells = np.argwhere(world.reachable)
    cost = world.board.move_cost

    def pick():
        return tuple(int(x) for x in cells[rng.integers(len(cells))])

    made = 0
    while made < CASES:
        pos = pick()
        if pos == world.goal:
            continue
        old = world.graph.path(cost, pos, pick())
        if not old:
            continue
        kind = made % 3
        if kind == 0:
            new = list(old)
        elif kind == 1:
            new = world.graph.path(cost, pos, pick())
        else:
            new = []
        budget = float(rng.uniform(0.0, _need(world, pos, old[0])))
        made += 1
        yield pos, old, new, budget, int(rng.integers(1, REPLAN + 1))


def _reset(world: World, t0: int, pos, path, budget) -> None:
    world.t, world.pos, world.path, world.budget = t0, pos, list(path), budget
    world.hp, world.outcome = world.max_hp, Outcome.RUNNING


@pytest.mark.slow
@pytest.mark.parametrize("scenario,seed", BOARDS)
def test_advance_matches_the_world(scenario, seed):
    """위험 필터 점검의 모의 걷기 = 실제 판. 환경의 한 판단(최대 8틱, 도착하면 멈춤)과 같은 틀로 잰다."""
    world = _quiet_world(scenario, seed)
    solver = Solver(world.board, world.zone, world.layers, world.max_ticks, world.mode, world.goal, world.graph)
    t0 = world.t
    rng = np.random.default_rng(seed)
    turned = 0
    for pos, old, new, budget, ticks in _cases(world, rng):
        state = State(t0, pos, world.max_hp, budget, old[0])
        predicted = solver.advance(state, new, ticks)
        _reset(world, t0, pos, old, budget)
        world.set_path(list(new))
        for _ in range(ticks):
            events = world.tick()
            if world.done or events.arrived or events.discovered:
                break
        turned += budget >= 1.0 and (new[:1] != old[:1])
        where = f"{scenario}/{seed} 출발 {pos} 여유 {budget:.2f} 새 길 {new[:2]} {ticks}틱"
        if predicted is None:
            assert world.done and world.outcome is not Outcome.SUCCESS, where
            continue
        assert (predicted.t, predicted.pos) == (world.t, world.pos), where
        assert predicted.budget == pytest.approx(world.budget), where
        assert predicted.hp == pytest.approx(world.hp), where
    print(f"{scenario}: 걷는 도중 틀거나 선 경우 {turned}개")


@pytest.mark.slow
@pytest.mark.parametrize("scenario,seed", BOARDS)
def test_walk_matches_the_world(scenario, seed):
    """신의 경로 재생 = 실제 판. 걸음 사이(여유 1 미만)에서 길 끝까지 걷는다."""
    world = _quiet_world(scenario, seed)
    solver = Solver(world.board, world.zone, world.layers, world.max_ticks, world.mode, world.goal, world.graph)
    t0 = world.t
    rng = np.random.default_rng(seed + 100)
    checked = 0
    for pos, old, new, budget, _ in _cases(world, rng):
        if not new:
            continue
        budget = min(budget, 0.99)
        predicted = solver.walk(State(t0, pos, world.max_hp, budget), new)
        _reset(world, t0, pos, [], budget)
        world.set_path(list(new))
        while not world.done and world.path:
            world.tick()
        where = f"{scenario}/{seed} 출발 {pos} 여유 {budget:.2f} 길 {len(new)}칸"
        if predicted is None:
            assert world.done and world.outcome is not Outcome.SUCCESS, where
            continue
        if world.done and world.pos != new[-1]:
            continue  # 시간이 다 돼서 판이 끝났다. walk는 끝까지 간 상태를 주므로 비교하지 않는다
        assert (predicted.t, predicted.pos) == (world.t, world.pos), where
        assert predicted.budget == pytest.approx(world.budget), where
        checked += 1
    assert checked > CASES // 3
