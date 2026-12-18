"""목표형 판: 출발지 규칙, 후보, 신, 비교 기준."""

import numpy as np
import pytest
import yaml

from ariadne_nav.agents.escape_count import EscapeCount
from ariadne_nav.agents.oracle import Oracle, State, play_plan
from ariadne_nav.config import CONFIG_DIR, load_config
from ariadne_nav.core.rules import check_ratio_rule
from ariadne_nav.core.solver import LETHAL, WAIT_WINDOW, Solver
from ariadne_nav.core.world import Outcome, PublicView, World
from ariadne_nav.env.ariadne_env import AriadneEnv
from ariadne_nav.env.candidates import ForwardCandidates
from ariadne_nav.env.observation import ObservationBuilder
from ariadne_nav.eval.runner import GOAL_METHODS, evaluate
from ariadne_nav.hazards.layers import FieldLayer
from ariadne_nav.hazards.threats import EnemyLayer, ThreatLayer
from scripts.hazard_property_table import table
from tests.test_threats import small


@pytest.mark.parametrize("scenario", ["retreat", "cbrn"])
@pytest.mark.parametrize("seed", range(4))
def test_spawn_follows_the_plan_rules(scenario, seed):
    cfg = small(scenario)
    world = World(cfg, seed)
    rules = cfg["spawn"]
    gap = np.hypot(world.pos[0] - world.goal[0], world.pos[1] - world.goal[1]) * world.board.cell_m
    assert gap >= rules["min_goal_distance_m"] - world.board.cell_m
    assert gap <= rules["max_goal_distance_m"] + world.board.cell_m
    assert world.reachable[world.pos] and world.reachable[world.goal]
    h, w = world.board.shape
    edge = min(world.goal[0], world.goal[1], h - 1 - world.goal[0], w - 1 - world.goal[1])
    assert edge <= world.board.cells_for(cfg["goal"]["edge_margin_m"])
    for layer in world.layers:
        danger = layer.danger_now() if isinstance(layer, ThreatLayer) else layer.truth > 0
        assert not danger[world.pos], layer.spec.name
    solver = Solver(world.board, world.zone, world.layers, world.max_ticks, world.mode, world.goal)
    assert solver.solvable(State(0, world.pos, world.hp, 0.0))


@pytest.mark.parametrize("scenario", ["retreat", "cbrn"])
def test_same_seed_makes_the_same_board(scenario):
    cfg = small(scenario)
    a, b = World(cfg, 7), World(cfg, 7)
    assert a.pos == b.pos and a.goal == b.goal
    for x, y in zip(a.layers, b.layers):
        assert np.array_equal(x.truth, y.truth)


@pytest.mark.parametrize("scenario", ["retreat", "cbrn"])
def test_full_size_boards_build(scenario):
    world = World(load_config(scenario), 0)
    assert world.board.shape == (256, 256)
    assert world.mode == "goal" and world.goal is not None


@pytest.mark.parametrize("scenario", ["retreat", "cbrn"])
def test_boards_can_shrink_to_debug_size(scenario):
    cfg = load_config(scenario, {
        "board": {"size": 20},
        "max_ticks": 80,
        "spawn": {"min_goal_distance_m": 80.0, "max_goal_distance_m": 400.0, "hazard_clearance_m": 0.0, "require_solvable": False},
        "action": {"reach_m": 80.0},
    })
    # 위험 얼룩은 m 단위라 20칸 판에서는 줄여 준다
    cfg["hazards"] = [{**h, "patch_radius_m": 30.0} if "patch_radius_m" in h else h for h in cfg["hazards"]]
    assert World(cfg, 0).board.shape == (20, 20)


@pytest.mark.parametrize("scenario", ["retreat", "cbrn"])
@pytest.mark.parametrize("seed", range(6))
def test_oracle_plan_survives_in_the_real_world(scenario, seed):
    """신의 표가 World의 판정과 조금이라도 다르면 여기서 죽는다."""
    cfg = small(scenario)
    cfg["hazards"] = [dict(h) for h in cfg["hazards"]]
    for h in cfg["hazards"]:
        if "death_prob" in h:
            h["death_prob"] = min(0.3, h["death_prob"] * 6)
    oracle = Oracle(cfg, seed)
    plan = oracle.plan()
    if plan is None:
        pytest.skip("이 시드는 신도 못 산다")
    world = World(cfg, seed)
    play_plan(world, plan)
    assert world.outcome is Outcome.SUCCESS, world.killer


@pytest.mark.parametrize("seed", range(5))
def test_fast_answers_never_claim_a_path_that_full_search_denies(seed):
    cfg = small()
    oracle = Oracle(cfg, seed)
    states = [oracle.start, State(40, oracle.start.pos, 100.0, 0.0), State(120, oracle.start.pos, 100.0, 0.0)]
    for state in states:
        full = oracle._search(state, keep_parents=False) is not None
        assert oracle.solvable(state) == full
        if oracle._quick_walk(state):
            assert full
        if oracle._search(state, False, WAIT_WINDOW) is not None:
            assert full


def test_walking_into_a_lethal_tick_counts_as_death():
    oracle = Oracle(small(), 0)
    start = oracle.start
    step = next(
        (start.pos[0] + dr, start.pos[1] + dc)
        for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0))
        if oracle.walk(start, [(start.pos[0] + dr, start.pos[1] + dc)]) is not None
    )
    arrived = oracle.walk(start, [step])
    index = oracle._index(step)
    oracle.cum[arrived.t :, index] += LETHAL
    assert oracle.walk(start, [step]) is None


PARTS = ("board", "max_ticks", "spawn", "action", "escape", "goal", "hazards")


def make_env(scenario="retreat", seed=1):
    env = AriadneEnv(scenario, {k: v for k, v in small(scenario).items() if k in PARTS})
    return env, *env.reset(seed=seed)


def test_candidates_all_move_toward_the_goal():
    env, obs, info = make_env()
    cells = info["candidates"]
    valid = info["candidate_valid"]
    to_goal = info["to_goal"]
    me = to_goal[env.world.pos]
    assert tuple(cells[0]) == env.world.goal
    assert (to_goal[cells[valid, 0], cells[valid, 1]] < me).all()
    gap = np.hypot(cells[1:, 0] - env.world.pos[0], cells[1:, 1] - env.world.pos[1])[valid[1:]]
    assert (gap <= env.candidates.reach).all()
    assert isinstance(env.candidates, ForwardCandidates)


def test_goal_distance_uses_only_public_terrain():
    a, *_ = make_env(seed=2)
    b = AriadneEnv("retreat", {k: v for k, v in small().items() if k in PARTS})
    b.reset(seed=2, options={"hidden_seed": 123})
    if a.world.goal == b.world.goal:
        assert np.array_equal(a.candidates.to_goal, b.candidates.to_goal)


def _hand_view(shape, pos, goal, risk, deadline):
    empty = np.zeros(shape, dtype=np.float32)
    every = np.ones(shape, dtype=bool)
    return PublicView(
        t=0, stage=0, num_stages=0, pos=pos, hp=100.0, max_hp=100.0, time_left_frac=1.0,
        point_prob=risk, point_confirmed=np.zeros(shape, dtype=bool), field_estimate=empty,
        damage_intensity=empty, exposure=empty, safe_now=every, safe_next=every, view=every,
        visited=np.zeros(shape, dtype=bool), goal=goal, deadline_ticks=deadline, threat_reach=empty,
    )


def _hand_info(risk, candidates, deadline=500):
    h, w = risk.shape
    goal = (h // 2, w - 1)
    pos = (h // 2, 0)
    cost = np.ones(risk.shape)
    from skimage.graph import MCP_Geometric

    to_goal, _ = MCP_Geometric(cost, fully_connected=True).find_costs([goal])
    rows, cols = np.mgrid[2:h:4, 2:w:4]
    return {
        "view": _hand_view(risk.shape, pos, goal, risk, deadline),
        "candidates": np.array(candidates),
        "action_mask": np.ones(len(candidates), dtype=bool),
        "move_cost": cost,
        "to_goal": to_goal,
        "nodes": np.stack([rows.ravel(), cols.ravel()], axis=1),
    }


@pytest.mark.parametrize("k", [1, 2])
def test_escape_count_prefers_the_candidate_with_more_ways_forward(k):
    risk = np.zeros((48, 48), dtype=np.float32)
    # 위쪽 길목 앞에 벽처럼 위험을 둘러서 앞으로 갈 길을 막는다
    risk[:24, 16] = 1.0
    risk[24, :17] = 1.0
    cfg = load_config("retreat", {"escape": {"hop_ticks": 16}})
    agent = EscapeCount(cfg, k)
    info = _hand_info(risk, [(10, 12), (36, 12)])
    counts, _, _ = agent.goal_counts(info)
    assert counts[1] > counts[0]
    assert agent.act({}, info) == 1


def test_escape_count_goes_to_the_goal_when_it_is_one_hop_away():
    risk = np.zeros((32, 32), dtype=np.float32)
    agent = EscapeCount(load_config("retreat", {"escape": {"hop_ticks": 40}}), 1)
    info = _hand_info(risk, [(16, 31), (8, 8)])
    assert agent.act({}, info) == 0


def test_escape_count_avoids_candidates_that_miss_the_deadline():
    risk = np.zeros((32, 32), dtype=np.float32)
    agent = EscapeCount(load_config("retreat", {"escape": {"hop_ticks": 8}}), 1)
    info = _hand_info(risk, [(2, 14), (16, 14)], deadline=33)
    assert agent.act({}, info) == 1


def test_v2_only_compares_candidates_that_move_forward():
    risk = np.zeros((48, 48), dtype=np.float32)
    # 뒤쪽 후보는 앞이 트여 있어도 거의 나아가지 않는다. v1은 그쪽을 고른다.
    risk[:, 30] = 1.0
    risk[20:28, 30] = 0.0
    cfg = load_config("retreat", {"escape": {"hop_ticks": 16}})
    info = _hand_info(risk, [(24, 4), (24, 26)])
    first = EscapeCount(cfg, 1)
    second = EscapeCount(cfg, 1, 0.5)
    counts, _, _ = first.goal_counts(info)
    assert counts[0] > counts[1]
    assert first.act({}, info) == 0
    assert second.act({}, info) == 1


def test_v2_runs_on_a_goal_board():
    over = {k: v for k, v in small().items() if k in PARTS}
    episodes = evaluate("retreat", ("escape_v2_k1", "escape_v2_k2"), range(2), over, workers=1, judge=False)
    assert all(e.outcome is not Outcome.RUNNING for e in episodes)


def test_baselines_finish_on_a_goal_board():
    cfg_over = {k: v for k, v in small().items() if k in PARTS}
    episodes = evaluate("retreat", GOAL_METHODS, range(2), cfg_over, workers=1, judge=True)
    assert len(episodes) == len(GOAL_METHODS) * 2
    assert all(e.outcome is not Outcome.RUNNING for e in episodes)


def test_gear_slows_movement_and_cuts_contamination():
    cfg = small("cbrn")
    plain = dict(cfg)
    plain["gear"] = {"worn": False}
    worn, bare = World(cfg, 3), World(plain, 3)
    finite = np.isfinite(bare.board.move_cost)
    ratio = worn.board.move_cost[finite] / bare.board.move_cost[finite]
    assert ratio == pytest.approx(1.0 / cfg["gear"]["speed_scale"])
    assert worn.public_view().gear and not bare.public_view().gear
    field_worn = next(l for l in worn.layers if isinstance(l, FieldLayer))
    field_bare = next(l for l in bare.layers if isinstance(l, FieldLayer))
    assert field_worn.spec.damage_per_tick == pytest.approx(field_bare.spec.damage_per_tick * cfg["gear"]["field_damage_scale"])


def test_top_cover_and_threat_reach_reach_the_observation():
    cfg = small()
    world = World(cfg, 0)
    builder = ObservationBuilder(world.board, cfg)
    enemy = next(l for l in world.layers if isinstance(l, EnemyLayer))
    r, c = world.pos
    enemy.belief.sight(np.array([r]), np.array([c]))
    obs = builder.build(world.public_view())
    assert obs["global"][14].max() > 0.0
    assert obs["local"][14].shape == (32, 32)
    assert obs["local"][15, 16, 16] == pytest.approx(1.0)
    assert 0.0 <= obs["local"][7].min() and obs["local"][7].max() <= 1.0
    assert obs["local"][7, 16, 16] == pytest.approx(0.5)


def test_known_threat_reach_counts_as_risk():
    world = World(small(), 0)
    enemy = next(l for l in world.layers if isinstance(l, EnemyLayer))
    r, c = world.pos
    enemy.belief.sight(np.array([r]), np.array([c]))
    view = world.public_view()
    assert view.risk_map()[r, c] == pytest.approx(1.0)
    assert view.threat_reach[r, c] == pytest.approx(1.0)


def test_lethal_outcome_is_punished_like_any_death():
    env, obs, info = make_env()
    world = env.world
    enemy = next(l for l in world.layers if isinstance(l, EnemyLayer))
    enemy.pos[0] = world.pos
    enemy.evolve = lambda: enemy.firing.fill(True)
    _, reward, done, _, _ = env.step(0)
    assert done and reward <= -9.0


def test_timeout_reward_comes_from_the_config():
    # 같은 판, 같은 행동에서 reward.timeout만 다르면 보상 차이가 그 값과 같다 (11/20). 기본값 0은 예전 보상이다.
    rewards = {}
    for timeout in (None, -10.0):
        env, obs, info = make_env()
        assert env.cfg["reward"]["timeout"] == 0.0
        if timeout is not None:
            env.cfg["reward"]["timeout"] = timeout
        env.world.t = env.world.max_ticks - 1
        _, reward, done, _, info = env.step(0)
        assert done and info["outcome"] == "TIMEOUT"
        rewards[timeout] = reward
    assert rewards[-10.0] - rewards[None] == pytest.approx(-10.0)


def test_ratio_rule_stays_quiet_on_goal_boards_for_now():
    cfg = load_config("retreat")
    world = World(cfg, 0)
    assert check_ratio_rule(cfg, world.zone, world.board.cell_m, [l.spec for l in world.layers]) == []


def test_main_split_mixes_domains_and_map_types():
    with (CONFIG_DIR / "splits" / "main_mixed.yaml").open(encoding="utf-8") as f:
        split = yaml.safe_load(f)
    military = {"retreat", "cbrn", "urban", "cqb"}
    outdoor, city, building = {"retreat", "cbrn"}, {"urban", "radiation"}, {"cqb", "fire"}
    for side in ("train", "test"):
        names = set(split[side])
        assert names & military and names - military
        assert len(names & outdoor) == len(names & city) == len(names & building) == 1
    assert not set(split["train"]) & set(split["test"])


def test_property_table_marks_unseen_combinations():
    lines = table(["retreat", "cbrn"], ["retreat"])
    text = "\n".join(lines)
    assert "처음 보는 조합" in text and "본 조합" in text and "학습 판" in text
    assert len(lines) > 8
