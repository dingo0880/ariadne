"""기능 점검에서 나온 결함 19건이 다시 생기지 않는지 고정한다. 항목 번호는 점검 보고서와 같다."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from ariadne_nav.agents.travel import travel_times
from ariadne_nav.config import CONFIG_DIR, load_config
from ariadne_nav.core.board import DIRS, Board, Terrain, step_need
from ariadne_nav.core.moves import MoveGraph
from ariadne_nav.core.pathing import plan_path
from ariadne_nav.core.safezone import NoShrinkSchedule
from ariadne_nav.core.solver import Solver, State
from ariadne_nav.core.world import Outcome, PublicView, World
from ariadne_nav.env.ariadne_env import AriadneEnv
from ariadne_nav.env.candidates import SpacedCandidates
from ariadne_nav.env.observation import ReducedGrid
from ariadne_nav.eval.filter_check import _survives
from ariadne_nav.eval.runner import evaluate
from ariadne_nav.hazards.layers import FieldLayer, PointLayer, build_layers
from ariadne_nav.hazards.model import HazardSpec
from ariadne_nav.rng import make_streams
from ariadne_nav.sensing.belief import PointBelief
from ariadne_nav.sensing.los import Viewshed, line_of_sight
from ariadne_nav.terrain.costs import blocked_steps, move_cost_map
from tests.conftest import make_board

GAS = dict(
    name="gas", visibility="HIDDEN", shape="FIELD", dynamics="STATIC", damage="CUMULATIVE",
    severity=3, damage_per_tick=8.0, detect_prob=1.0, sources_per_km2=0.0, detect_radius_m=10.0,
)
MINE = dict(
    name="mine", visibility="HIDDEN", shape="POINT", dynamics="STATIC", damage="INSTANT_DEATH",
    severity=5, detect_prob=1.0, count_per_km2=100.0,
)
BASE = {"hazards": [], "board": {"size": 20}, "zone": {"type": "none"}, "max_ticks": 30}


def plain_board(cost, height=None):
    cost = np.asarray(cost, dtype=np.float32)
    zero = np.zeros(cost.shape, dtype=np.float32)
    ground = zero.copy() if height is None else np.asarray(height, dtype=np.float32)
    return Board(10.0, ground, zero.copy(), np.zeros(cost.shape, dtype=np.int8), cost, zero.copy(), zero.copy())


def field_on(board, hit):
    spec = HazardSpec.from_config({**GAS, "damage_per_tick": 1.0})
    layer = FieldLayer(spec, board, np.zeros((0, 2), dtype=int), np.random.default_rng(0))
    layer.truth = hit.astype(np.float32)
    return layer


def world_exhaustive(cost, solver, start, hp, goal):
    """World의 규칙을 한 틱씩 그대로 따라가며 모든 선택을 시험한다."""
    h, w = cost.shape

    @lru_cache(maxsize=None)
    def search(t, r, c, life, budget, heading):
        if (r, c) == goal:
            return True
        if t >= solver.horizon:
            return False
        options = [None] + [(r + dr, c + dc) for dr, dc in DIRS]
        for nxt in options:
            if nxt is not None:
                nr, nc = nxt
                if not (0 <= nr < h and 0 <= nc < w) or not np.isfinite(cost[nr, nc]):
                    continue
                if nr != r and nc != c and not (np.isfinite(cost[r, nc]) and np.isfinite(cost[nr, c])):
                    continue
            b = budget
            if b >= 1.0 and nxt != heading:
                b = 0.0
            pos, pending = (r, c), None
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
            left = life - float(solver.cum[t + 1, cell] - solver.cum[t, cell])
            if left > 1e-9 and search(t + 1, pos[0], pos[1], round(left, 6), b, pending):
                return True
        return False

    return search(0, start[0], start[1], hp, 0.0, None)


def test_f01_oracle_accepts_the_reported_route():
    cost = [[1.0, 1.5, 1.0, 2.25], [np.inf, 1.0, 1.75, 1.0], [1.5, 3.0, 1.25, np.inf], [1.25, 3.0, 1.75, 1.0]]
    board = plain_board(cost)
    hit = np.array([[5.0, 2.0, 0.0, 0.0], [15.0, 5.0, 0.0, 0.0], [0.0, 0.0, 15.0, 5.0], [15.0, 15.0, 0.0, 15.0]])
    solver = Solver(board, NoShrinkSchedule((4, 4)), [field_on(board, hit)], 12, "goal", (3, 3))
    assert solver._search(State(0, (0, 0), 35.0), keep_parents=False) is not None


@pytest.mark.parametrize("seed", range(40))
def test_f01_full_search_equals_exhaustive_world_play(seed):
    rng = np.random.default_rng(seed)
    n = 4
    cost = rng.choice([1.0, 1.25, 1.5, 1.8, 2.3, 3.0], (n, n)).astype(np.float32)
    cost[rng.random((n, n)) < 0.12] = np.inf
    cost[0, 0] = cost[n - 1, n - 1] = 1.0
    hit = rng.choice([0.0, 0.0, 2.0, 5.0, 15.0], (n, n))
    board = plain_board(cost)
    horizon = 10
    solver = Solver(board, NoShrinkSchedule((n, n)), [field_on(board, hit)], horizon, "goal", (n - 1, n - 1))
    full = solver._search(State(0, (0, 0), 30.0), keep_parents=False) is not None
    assert full == world_exhaustive(cost, solver, (0, 0), 30.0, (n - 1, n - 1))
    assert solver.solvable(State(0, (0, 0), 30.0)) == full


def test_f01_dead_end_never_comes_back_along_a_real_trace():
    """판정이 정확하면 한번 불가능해진 뒤 다시 가능해지지 않는다."""
    cfg = load_config("debug_chain")
    env = AriadneEnv("debug_chain")
    obs, info = env.reset(seed=5)
    from ariadne_nav.agents.oracle import Oracle
    from ariadne_nav.agents.random_agent import RandomAgent

    oracle = Oracle(cfg, 5)
    agent = RandomAgent(np.random.default_rng(1))
    flags = []
    done = False
    while not done:
        world = env.world
        flags.append(oracle.solvable(State(world.t, world.pos, world.hp, world.budget, world.path[0] if world.path else None)))
        obs, _, done, _, info = env.step(agent.act(obs, info))
    assert all(a or not b for a, b in zip(flags, flags[1:]))


def test_f02_replanning_keeps_progress_on_the_same_step():
    env = AriadneEnv("debug_minefield", {**BASE, "action": {"replan_every": 1}})
    env.reset(seed=1)
    world = env.world
    world.pos = (10, 10)
    world.board.move_cost[:] = 1.5
    world.graph = MoveGraph(world.board.move_cost)
    for _ in range(3):
        env._cells[:] = [10, 11]
        env._mask[:] = True
        env.step(0)
    assert world.pos == (10, 11)


def test_f02_turning_mid_step_loses_the_stored_time_but_not_the_carry():
    env = AriadneEnv("debug_minefield", {**BASE})
    env.reset(seed=1)
    world = env.world
    world.pos = (10, 10)
    world.budget = 0.5
    world.path = []
    world.board.move_cost[:] = 2.0
    world.set_path([(10, 11)])
    assert world.budget == 0.5, "걸음을 막 마친 뒤의 소수 여유는 남는다"
    world.tick()
    assert world.budget == 1.5 and world.pos == (10, 10)
    world.set_path([(10, 11)])
    assert world.budget == 1.5, "같은 칸으로 계속 가면 그대로다"
    world.set_path([(11, 10)])
    assert world.budget == 0.0, "걸음 도중에 틀면 잃는다"


def test_f03_time_calculation_obeys_the_corner_rule():
    cost = np.full((3, 3), np.inf)
    np.fill_diagonal(cost, 1.0)
    assert not np.isfinite(travel_times(cost, (0, 0))[2, 2])
    assert plan_path(cost, (0, 0), (2, 2)) == []


def test_f04_time_calculation_matches_real_ticks():
    assert travel_times(np.array([[1.0, 8.0]]), (0, 0))[0, 1] == 8.0
    assert travel_times(np.array([[1.0, 2.0]]), (0, 0))[0, 1] == 2.0


@pytest.mark.parametrize("seed", range(6))
def test_f04_time_estimate_equals_the_world_on_real_terrain(seed):
    cfg = load_config("debug_chain", {"hazards": [], "zone": {"outside_damage": [0.0, 0.0, 0.0]}, "max_ticks": 200, "zone": {"wait_ticks": 200}})
    world = World(cfg, seed)
    rng = np.random.default_rng(seed)
    cells = np.argwhere(world.reachable)
    target = tuple(int(x) for x in cells[rng.integers(len(cells))])
    predicted = world.graph.times(world.board.move_cost, world.pos)[target]
    world.set_path(world.graph.path(world.board.move_cost, world.pos, target))
    ticks = 0
    while world.pos != target:
        world.tick()
        ticks += 1
    assert ticks == predicted


def empty_view(size, pos):
    zero = np.zeros((size, size), dtype=np.float32)
    return PublicView(
        0, 0, 1, pos, 100.0, 100.0, 1.0, zero.copy(), zero.astype(bool), zero.copy(), zero.copy(), zero.copy(),
        ~zero.astype(bool), ~zero.astype(bool), zero.astype(bool), zero.astype(bool), None, 100,
    )


def test_f05_candidate_is_inside_the_safe_zone():
    view = empty_view(128, (0, 0))
    view.safe_next[:] = False
    view.safe_next[1, 1] = True
    generator = SpacedCandidates(np.ones((128, 128), dtype=bool), ReducedGrid((128, 128), 64), 1, 0.5)
    cells, _ = generator.generate(view)
    assert view.safe_next[tuple(cells[0])]


def test_f06_filter_check_counts_only_the_next_decision():
    env = AriadneEnv("debug_minefield", {**BASE, "max_ticks": 2})
    env.reset(seed=1)
    world = env.world
    world.pos = (10, 10)
    world.board.move_cost[:] = 1.0
    world.graph = MoveGraph(world.board.move_cost)
    solver = Solver(world.board, world.zone, world.layers, 2, "survival", None, world.graph)
    assert _survives(env, solver, State(0, (10, 10), 100.0), np.array([10, 18]), np.zeros((20, 20)))


def test_f07_damage_channel_adds_overlapping_hazards():
    cfg = load_config("step1_demo")
    world = World(load_config("step1_demo", BASE), 1)
    world.layers = []
    for name, per_tick in (("fire", 8.0), ("gas", 3.0)):
        spec = HazardSpec.from_config({**GAS, "name": name, "damage_per_tick": per_tick})
        layer = FieldLayer(spec, world.board, np.array([world.pos]), np.random.default_rng(0))
        layer.belief.estimate[world.pos] = 1.0
        world.layers.append(layer)
    shown = float(world.public_view().damage_intensity[world.pos]) * float(cfg["obs"]["max_damage_per_tick"])
    assert shown == pytest.approx(world._apply_damage())


def test_f08_field_sensing_uses_detection_probability():
    board = plain_board(np.ones((20, 20)))
    never = FieldLayer(HazardSpec.from_config({**GAS, "detect_prob": 0.0}), board, np.array([[10, 10]]), np.random.default_rng(0))
    assert never.sense(np.array([10]), np.array([10]), np.random.default_rng(1)) == 0
    assert never.belief.estimate[10, 10] == 0.0
    half = FieldLayer(HazardSpec.from_config({**GAS, "detect_prob": 0.5}), board, np.array([[10, 10]]), np.random.default_rng(0))
    half.truth[:] = 1.0
    rr, cc = np.nonzero(np.ones((20, 20), dtype=bool))
    half.sense(rr, cc, np.random.default_rng(1))
    assert 0.3 < (half.belief.estimate > 0.0).mean() < 0.7


def test_f09_safe_cell_stays_safe_and_only_new_mines_raise_neighbours():
    belief = PointBelief((5, 5), neighbor_boost=0.25, neighbor_radius=2)
    belief.clear((2, 2))
    belief.update(np.array([2]), np.array([3]), np.array([True]), 0.3)
    assert belief.prob[2, 2] == 0.0
    before = belief.prob.copy()
    belief.update(np.array([2]), np.array([3]), np.array([True]), 0.3)
    assert np.array_equal(belief.prob, before), "이미 아는 지뢰는 주변을 다시 올리지 않는다"


def test_f10_zero_density_means_no_source():
    board = plain_board(np.ones((20, 20)))
    layers = build_layers({"hazards": [GAS]}, board, (0, 0), make_streams(1))
    assert len(layers[0].sources) == 0
    forced = build_layers({"hazards": [{**GAS, "min_sources": 2}]}, board, (0, 0), make_streams(1))
    assert len(forced[0].sources) == 2


def test_f11_flat_land_without_water_builds():
    cfg = load_config("debug_minefield", {"hazards": [], "terrain": {"water_frac": 0.0, "relief_m": 0.0, "forest_frac": 0.0}})
    world = World(cfg, 1)
    assert (world.board.terrain != int(Terrain.WATER)).all()
    assert world.board.passable.all()


def test_f11_water_share_is_exact_even_when_heights_tie():
    cfg = load_config("debug_minefield", {"hazards": [], "terrain": {"water_frac": 0.1, "relief_m": 0.0, "forest_frac": 0.0}})
    world = World(cfg, 1)
    assert (world.board.terrain == int(Terrain.WATER)).sum() == round(0.1 * world.board.terrain.size)


def test_f12_masked_action_is_never_executed():
    env = AriadneEnv("debug_minefield", BASE)
    env.reset(seed=1)
    world = env.world
    world.pos = (10, 10)
    world.board.move_cost[:] = 1.0
    world.graph = MoveGraph(world.board.move_cost)
    mine = PointLayer(HazardSpec.from_config(MINE), world.board, np.zeros((0, 2), dtype=int))
    world.layers = [mine]
    _, info = env._observe()
    index = 1
    target = tuple(info["candidates"][index])
    mine.truth[target] = True
    mine.belief.confirmed[target] = True
    mine.belief.prob[target] = 1.0
    _, info = env._observe()
    assert not info["action_mask"][index]
    world.pos = (target[0], target[1] - 1) if target[1] > 0 else (target[0], target[1] + 1)
    _, _, _, _, info = env.step(index)
    assert world.outcome is not Outcome.DEAD_INSTANT
    assert info["action_replaced"]


def test_f13_no_survival_reward_on_the_tick_of_death():
    env = AriadneEnv("debug_minefield", {
        "hazards": [], "agent": {"max_hp": 1.0},
        "zone": {"wait_ticks": 1, "shrink_ticks": 1, "outside_damage": [100.0]},
    })
    env.reset(seed=1)
    env.world.t = 1
    env.world.pos = (0, 0)
    env._cells[:] = [0, 0]
    _, reward, _, _, info = env.step(0)
    assert info["outcome"] == "DEAD_ZONE"
    assert reward == pytest.approx(-11.0)


def test_f14_seed_iterator_is_used_by_every_method():
    episodes = evaluate("debug_minefield", ("random", "greedy"), iter([0]), workers=1, judge=False)
    assert [e.method for e in episodes] == ["random", "greedy"]


def test_f15_removing_a_hazard_leaves_the_others_alone():
    board = plain_board(np.ones((20, 20)))
    gas = {**GAS, "sources_per_km2": 100.0}
    both = build_layers({"hazards": [MINE, gas]}, board, (0, 0), make_streams(9))
    only = build_layers({"hazards": [gas]}, board, (0, 0), make_streams(9))
    assert np.array_equal(both[1].sources, only[0].sources)


def test_f15_duplicate_names_are_refused():
    board = plain_board(np.ones((20, 20)))
    with pytest.raises(ValueError):
        build_layers({"hazards": [MINE, MINE]}, board, (0, 0), make_streams(9))


def test_f16_configs_live_inside_the_package():
    package = Path(__file__).resolve().parents[1] / "ariadne_nav"
    assert CONFIG_DIR == package / "configs"
    assert (CONFIG_DIR / "common.yaml").exists() and (CONFIG_DIR / "splits" / "main_mixed.yaml").exists()
    text = (package.parent / "pyproject.toml").read_text(encoding="utf-8")
    assert "configs/scenarios/*.yaml" in text


def test_f17_gif_name_names_the_real_winner():
    source = (Path(__file__).resolve().parents[1] / "ariadne_nav/eval/step3.py").read_text(encoding="utf-8")
    wins = source.index("for seed in wins:")
    losses = source.index("for seed in losses:")
    assert 'f"{pair[1]}_beats_{pair[0]}_seed{seed}.gif"' in source[wins:losses]
    assert 'f"{pair[0]}_beats_{pair[1]}_seed{seed}.gif"' in source[losses:]


@pytest.mark.parametrize("seed", range(5))
def test_f18_runtime_sight_is_symmetric_and_equals_line_of_sight(cfg, seed):
    rng = np.random.default_rng(seed)
    n = 16
    terrain = rng.choice([int(Terrain.GRASS), int(Terrain.FOREST), int(Terrain.WALL)], (n, n), p=(0.75, 0.15, 0.1)).astype(np.int8)
    height = rng.uniform(0.0, 6.0, (n, n))
    board = make_board(cfg, terrain, height)
    shed = Viewshed(board, 80.0, 1.7, 2)
    views = {(r, c): shed.compute((r, c)) for r in range(n) for c in range(n)}
    for a, seen in views.items():
        for b in views:
            if a < b and np.hypot(a[0] - b[0], a[1] - b[1]) <= shed.radius:
                assert seen[b] == views[b][a]
                assert seen[b] == line_of_sight(board, a, b, 1.7, 2)


def test_f19_cliff_between_cells_cannot_be_crossed():
    cfg = load_config("step1_demo")
    height = np.tile(np.array([0.0, 100.0, 0.0, 100.0, 0.0, 100.0]), (6, 1))
    terrain = np.zeros((6, 6), dtype=np.int8)
    cost = move_cost_map(terrain, height, 10.0, cfg)
    assert np.isfinite(cost[2, 2:4]).all(), "칸 비용만 보면 지나갈 수 있어 보이는 입력이다"
    blocked = blocked_steps(height, 10.0, float(cfg["slope"]["max_slope"]))
    cost = np.where(np.isfinite(cost), cost, 1.5)
    graph = MoveGraph(cost, blocked)
    assert graph.path(cost, (2, 2), (2, 3)) == []
    assert graph.path(cost, (2, 2), (3, 2)) == [(3, 2)], "같은 높이로 걷는 건 된다"
    board = plain_board(cost, height)
    board.blocked_steps = blocked
    solver = Solver(board, NoShrinkSchedule((6, 6)), [], 30, "goal", (2, 3))
    assert not solver.solvable(State(0, (2, 2), 100.0))


def test_generated_boards_carry_their_cliff_table():
    world = World(load_config("debug_chain"), 0)
    assert world.board.blocked_steps is not None
    assert world.board.blocked_steps.shape == (8, *world.board.shape)
