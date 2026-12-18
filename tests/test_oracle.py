from functools import lru_cache

import numpy as np
import pytest

from ariadne_nav.agents.oracle import DIRS, Oracle, State, play_plan
from ariadne_nav.config import load_config
from ariadne_nav.core.board import Terrain
from ariadne_nav.core.board import step_need
from ariadne_nav.core.moves import MoveGraph
from ariadne_nav.core.solver import Solver
from ariadne_nav.core.world import Outcome, World
from ariadne_nav.eval.runner import play, play_oracle
from ariadne_nav.hazards.layers import PointLayer


def tiny_cfg():
    """시간이 빠듯해서 살 수 있는 판과 없는 판이 섞이는 작은 판."""
    over = {
        "board": {"size": 10},
        "terrain": {"relief_m": 30.0, "wavelength_m": 40.0},
        "zone": {"initial_radius_frac": 0.5, "radius_ratio": 0.3, "wait_ticks": 2, "shrink_ticks": 4,
                 "outside_damage": [40.0]},
        "max_ticks": 6,
    }
    return load_config("debug_minefield", over)


def brute_force(oracle: Oracle, state: State, world: World) -> bool:
    """틱마다 할 수 있는 모든 행동을 World 규칙대로 따라가 본다."""
    h, w = oracle.shape
    cost = world.board.move_cost.astype(float)
    mines = oracle.lethal.reshape(oracle.shape)

    @lru_cache(maxsize=None)
    def search(t, r, c, hp, budget, target):
        if t == oracle.horizon:
            return bool(oracle.final_safe[r * w + c]) and hp > 0
        choices = [None] + [(r + dr, c + dc) for dr, dc in DIRS]
        if target is not None:
            choices = [target]
        for nxt in choices:
            if nxt is not None:
                nr, nc = nxt
                if not (0 <= nr < h and 0 <= nc < w) or not np.isfinite(cost[nr, nc]) or mines[nr, nc]:
                    continue
                if nr != r and nc != c and not (np.isfinite(cost[r, nc]) and np.isfinite(cost[nr, c])):
                    continue
            b, pos = budget, (r, c)
            pending = None
            if nxt is None:
                b = 0.0
            else:
                b += 1.0
                need = float(step_need(cost[nxt], nxt[0] != r and nxt[1] != c))
                if b >= need:
                    b -= need
                    pos = nxt
                else:
                    pending = nxt
            cell = pos[0] * w + pos[1]
            left = hp - float(oracle.cum[t + 1, cell] - oracle.cum[t, cell])
            if left > 0 and search(t + 1, pos[0], pos[1], round(left, 6), round(b, 9), pending):
                return True
        return False

    return search(state.t, state.pos[0], state.pos[1], state.hp, 0.0, None)


def test_oracle_agrees_with_exhaustive_search():
    cfg = tiny_cfg()
    answers = []
    for seed in range(40):
        oracle = Oracle(cfg, seed)
        answer = oracle.solvable()
        assert answer == brute_force(oracle, oracle.start, World(cfg, seed)), f"시드 {seed}"
        answers.append(answer)
    # 쉬운 판만 있으면 시험이 되지 않는다
    assert 5 <= sum(answers) <= 35


@pytest.mark.parametrize("scenario", ["debug_minefield", "step1_demo"])
@pytest.mark.parametrize("seed", range(12))
def test_plan_really_survives_in_the_world(scenario, seed):
    cfg = load_config(scenario)
    oracle = Oracle(cfg, seed)
    plan = oracle.plan()
    if plan is None:
        pytest.skip("이 시드는 신도 살 수 없다")
    world = World(cfg, seed)
    play_plan(world, plan)
    assert world.outcome is Outcome.SUCCESS
    assert world.hp == pytest.approx(plan.final_hp)


def test_oracle_never_steps_on_a_mine():
    cfg = load_config("debug_minefield")
    for seed in range(20):
        oracle = Oracle(cfg, seed)
        plan = oracle.plan()
        if plan:
            cells = [c for c in plan.moves.values() if c is not None]
            assert not any(oracle.lethal[oracle._index(c)] for c in cells)


def test_oracle_can_be_blocked_by_a_wall_of_mines():
    cfg = load_config("debug_minefield", {"zone": {"outside_damage": [100.0]}})
    world = World(cfg, 2)
    final = world.zone.current_mask(world.max_ticks)
    oracle = Oracle(cfg, 2)
    # 마지막 원 전체를 지뢰로 덮으면 살 길이 없다
    oracle.lethal[final.ravel()] = True
    oracle.moves = oracle._move_table(world.board.move_cost.astype(float), oracle.lethal.reshape(oracle.shape), None)
    assert not oracle.solvable()


def test_being_too_late_is_a_dead_end():
    cfg = load_config("debug_minefield", {"hazards": []})
    oracle = Oracle(cfg, 5)
    final = oracle.final_safe.reshape(oracle.shape)
    far = tuple(int(x) for x in np.argwhere(~final & World(cfg, 5).board.passable)[0])
    assert not oracle.solvable(State(oracle.horizon, far, 100.0, 0.0))
    inside = tuple(int(x) for x in np.argwhere(final & World(cfg, 5).board.passable)[0])
    assert oracle.solvable(State(oracle.horizon, inside, 100.0, 0.0))


def test_dead_end_is_found_at_the_first_hopeless_tick():
    cfg = load_config("debug_minefield")
    oracle = Oracle(cfg, 1)
    good = oracle.start
    plan = oracle.plan(good)
    assert plan is not None
    far = next(
        tuple(int(x) for x in cell) for cell in np.argwhere(World(cfg, 1).board.passable)
        if not oracle.solvable(State(oracle.horizon - 1, tuple(int(x) for x in cell), 100.0, 0.0))
    )
    trace = [good, State(oracle.horizon - 1, far, 100.0, 0.0), State(oracle.horizon, far, 100.0, 0.0)]
    assert oracle.first_dead_tick(trace) == oracle.horizon - 1
    assert oracle.first_dead_tick([good]) is None


def test_dead_end_only_grows_along_an_episode():
    for seed in (1008, 1016, 1019):
        episode, env, trace = play("debug_minefield", "random", seed)
        oracle = Oracle(env.cfg, seed)
        flags = [oracle.solvable(s) for s in trace]
        assert flags == sorted(flags, reverse=True)
        dead = oracle.first_dead_tick(trace)
        if False in flags:
            assert trace[flags.index(False)].t == dead
        else:
            assert dead is None


def test_oracle_knows_how_gas_will_spread():
    cfg = load_config("step1_demo", {"board": {"size": 32}})
    cfg["hazards"] = [h for h in cfg["hazards"] if h["shape"] == "FIELD"]
    oracle = Oracle(cfg, 3)
    world = World(cfg, 3)
    for _ in range(5):
        world.tick()
    expected = np.zeros(oracle.shape)
    if not world.done:
        outside = ~world.zone.current_mask(world.t)
        expected[outside] = world.zone.outside_damage(world.t)
        for layer in world.layers:
            expected = expected + layer.truth * layer.spec.damage_per_tick
        assert oracle.cum[5] - oracle.cum[4] == pytest.approx(expected.ravel(), abs=1e-5)


def test_walk_matches_the_world():
    cfg = load_config("debug_minefield", {"hazards": []})
    oracle = Oracle(cfg, 4)
    world = World(cfg, 4)
    spot = tuple(int(x) for x in np.argwhere(world.reachable)[-1])
    world.set_subgoal(spot)
    path = list(world.path)[:5]
    state = oracle.walk(oracle.start, path)
    while world.pos != path[-1]:
        world.tick()
    assert state.t == world.t and state.pos == world.pos
    assert state.budget == pytest.approx(world.budget)


def test_walk_stops_at_a_mine():
    cfg = load_config("debug_minefield")
    world = World(cfg, 1)
    oracle = Oracle(cfg, 1)
    r, c = np.argwhere(world.layers[0].truth)[0]
    assert oracle.walk(State(0, (int(r), int(c) - 1), 100.0), [(int(r), int(c))]) is None


def test_play_oracle_marks_impossible_maps():
    assert play_oracle("debug_minefield", 1).outcome in (Outcome.SUCCESS, Outcome.ORACLE_UNSOLVABLE)


@pytest.mark.parametrize(
    "new_path",
    [[(16, 17), (16, 18)], [(16, 15), (16, 14)], []],
    ids=["same_way", "turn", "stop"],
)
def test_advance_matches_the_world_mid_step(new_path):
    """걸음 도중에 같은 쪽으로 가기, 틀기, 서기. 모의 걷기(advance)가 World와 같아야 한다 (점검 보고서 R06)."""
    cfg = load_config("debug_minefield", {"hazards": [], "board": {"size": 32}, "zone": {"type": "none"}, "max_ticks": 30})
    world = World(cfg, 2)
    world.board.move_cost[:] = 2.0
    world.known_cost = world.board.move_cost
    world.graph = MoveGraph(world.board.move_cost)
    world.layers, world.blocks = [], []
    world.pos, world.path, world.budget = (16, 16), [(16, 17)], 1.5
    solver = Solver(world.board, world.zone, world.layers, world.max_ticks, world.mode, world.goal, world.graph)
    state = State(world.t, world.pos, world.hp, world.budget, world.path[0])

    predicted = solver.advance(state, new_path, 4)
    world.set_path(list(new_path))
    for _ in range(predicted.t - state.t):
        world.tick()
    assert (predicted.t, predicted.pos) == (world.t, world.pos)
    assert predicted.budget == pytest.approx(world.budget)


def test_filter_check_sees_the_lost_step_when_turning():
    """보고서 R06 재현: 오른쪽으로 걷던 중 왼쪽 목표로 틀면 1틱 안에 못 움직여 독가스에 죽는다."""
    from ariadne_nav.env.ariadne_env import AriadneEnv
    from ariadne_nav.eval.filter_check import _survives
    from ariadne_nav.hazards.layers import FieldLayer
    from ariadne_nav.hazards.model import HazardSpec

    quiet = {"hazards": [], "board": {"size": 32}, "zone": {"type": "none"}, "max_ticks": 1,
             "mode": "goal", "goal": {"min_distance_m": 10.0}, "action": {"reach_m": 120.0}}
    env = AriadneEnv("debug_minefield", quiet)
    env.reset(seed=0)
    w = env.world
    w.pos, w.goal, w.hp = (16, 16), (16, 15), 10.0
    w.board.move_cost[:] = 2.0
    w.known_cost = w.board.move_cost
    w.graph = MoveGraph(w.board.move_cost)
    raw = dict(name="gas", visibility="HIDDEN", shape="FIELD", dynamics="STATIC", damage="CUMULATIVE",
               severity=3, damage_per_tick=20.0)
    gas = FieldLayer(HazardSpec.from_config(raw), w.board, np.array([[16, 16]]), np.random.default_rng(0))
    w.layers, w.blocks, w.path, w.budget = [gas], [], [(16, 17)], 1.5
    solver = Solver(w.board, w.zone, w.layers, 1, "goal", w.goal, w.graph)
    state = State(0, w.pos, 10.0, 1.5, (16, 17))

    predicted = _survives(env, solver, state, np.array([16, 15]), np.zeros(w.board.shape))
    env._cells[:] = [16, 15]
    env._mask[:] = True
    env.step(0)
    assert w.outcome is Outcome.DEAD_HAZARD
    assert predicted is False
