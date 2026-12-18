"""도시 판 생성기와 도시 판의 위험."""

import numpy as np
import pytest
from scipy import ndimage

from ariadne_nav.agents.greedy import Greedy
from ariadne_nav.agents.oracle import Oracle, play_plan
from ariadne_nav.config import load_config
from ariadne_nav.core.board import Terrain
from ariadne_nav.core.moves import MoveGraph
from ariadne_nav.core.solver import Solver, State
from ariadne_nav.core.world import Outcome, World
from ariadne_nav.env.ariadne_env import AriadneEnv
from ariadne_nav.env.candidates import ForwardCandidates
from ariadne_nav.env.observation import COST_CHANNEL, ObservationBuilder
from ariadne_nav.hazards.layers import BlockLayer, FieldLayer, _cross_section, _layer_kind
from ariadne_nav.hazards.model import Dynamics, HazardSpec, ViewerHeight
from ariadne_nav.hazards.score_map import ScoreMaps, _run_lengths
from ariadne_nav.hazards.threats import EnemyLayer
from ariadne_nav.rng import make_streams
from ariadne_nav.sensing.los import Viewshed, line_of_sight
from ariadne_nav.terrain.urban import generate_urban
from ariadne_nav.viz.render import draw_view, setup_font

CITIES = ["urban", "radiation"]
SMALL = {"board": {"size": 64}, "max_ticks": 160}


def board_of(scenario, seed, overrides=None):
    cfg = load_config(scenario, overrides)
    return generate_urban(cfg, make_streams(seed).terrain), cfg


def small_world(scenario, seed, names=None):
    """작은 도시 판. 난이도와 상관없이 규칙을 시험한다."""
    cfg = load_config(
        scenario,
        {
            **SMALL,
            "city": {"block_m": [40, 90]} if scenario == "urban" else {"block_m": [150, 300]},
            "action": {"reach_m": 60.0 if scenario == "urban" else 200.0},
            "goal": {"edge_margin_m": 30.0 if scenario == "urban" else 100.0},
            "spawn": {
                "min_goal_distance_m": 90.0 if scenario == "urban" else 300.0,
                "max_goal_distance_m": 150.0 if scenario == "urban" else 500.0,
                "hazard_clearance_m": 6.0 if scenario == "urban" else 20.0,
            },
        },
    )
    for raw in cfg["hazards"]:
        placement = raw.get("placement") or {}
        if "keep_out_m" in placement:
            placement["keep_out_m"] = 12.0
    if names is not None:
        cfg["hazards"] = [h for h in cfg["hazards"] if h["name"] in names]
    return cfg, World(cfg, seed)


def layer_named(world, name):
    return next(layer for layer in world.layers if layer.spec.name == name)


# 판 --------------------------------------------------------------------------------


@pytest.mark.parametrize("scenario", CITIES)
@pytest.mark.parametrize("seed", range(4))
def test_every_walkable_cell_is_connected(scenario, seed):
    board, _ = board_of(scenario, seed)
    labels, count = ndimage.label(board.passable)
    assert count == 1
    graph = MoveGraph(board.move_cost, board.blocked_steps)
    assert np.array_equal(graph.largest_region(board.passable), board.passable)


@pytest.mark.parametrize("scenario", CITIES)
@pytest.mark.parametrize("seed", range(4))
def test_each_room_has_one_or_two_doors_that_open_outside(scenario, seed):
    board, _ = board_of(scenario, seed)
    terrain = board.terrain
    rooms, count = ndimage.label(terrain == int(Terrain.FLOOR))
    assert count > 10
    doors = np.argwhere(terrain == int(Terrain.DOOR))
    per_room = np.zeros(count + 1, dtype=int)
    outdoor = np.isin(terrain, (int(Terrain.GRASS), int(Terrain.ROAD), int(Terrain.ALLEY)))
    for r, c in doors.tolist():
        near = [(r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)]
        near = [(y, x) for y, x in near if 0 <= y < terrain.shape[0] and 0 <= x < terrain.shape[1]]
        inside = {int(rooms[cell]) for cell in near if rooms[cell] > 0}
        assert len(inside) == 1, "문은 방 하나로 이어진다"
        assert any(outdoor[cell] for cell in near), "문 바깥은 땅이어야 한다"
        per_room[inside.pop()] += 1
    assert per_room[1:].min() == 1
    assert per_room.max() <= 2


@pytest.mark.parametrize("scenario", CITIES)
def test_walls_block_movement_and_roofs_block_the_sky(scenario):
    board, _ = board_of(scenario, 0)
    wall = board.terrain == int(Terrain.WALL)
    floor = board.terrain == int(Terrain.FLOOR)
    door = board.terrain == int(Terrain.DOOR)
    assert np.isinf(board.move_cost[wall]).all()
    assert (board.side_cover[wall | door] == 1.0).all()
    assert (board.top_cover[floor] == 1.0).all()
    assert (board.move_cost[floor | door] == 1.0).all()
    # 방 안 사람은 방을 볼 수 있어야 하므로 바닥의 건물 높이는 0이다
    assert (board.building_height_m[floor] == 0.0).all()
    assert (board.building_height_m[wall] > 0.0).all()


def test_street_widths_come_from_metres():
    board, cfg = board_of("urban", 0)
    wide = cfg["city"]["main_road_m"] / cfg["board"]["cell_m"]
    runs = _run_lengths(board.terrain == int(Terrain.ROAD))
    across = _run_lengths((board.terrain == int(Terrain.ROAD)).T).T
    narrow = np.minimum(runs, across)[board.terrain == int(Terrain.ROAD)]
    assert narrow.max() >= wide


def test_same_seed_same_city_and_other_seed_differs():
    a, _ = board_of("urban", 3)
    b, _ = board_of("urban", 3)
    c, _ = board_of("urban", 4)
    assert np.array_equal(a.terrain, b.terrain)
    assert np.array_equal(a.building_height_m, b.building_height_m)
    assert not np.array_equal(a.terrain, c.terrain)


def test_city_keeps_its_size_in_metres():
    """판을 키워도 건물 크기는 그대로다."""
    small, _ = board_of("urban", 1, {"board": {"size": 128}})
    large, _ = board_of("urban", 1)
    def mean_room(board):
        labels, count = ndimage.label(board.terrain == int(Terrain.FLOOR))
        return (labels > 0).sum() / count
    assert 0.6 < mean_room(small) / mean_room(large) < 1.6


@pytest.mark.parametrize("seed", range(4))
def test_city_can_shrink_to_debug_size(seed):
    board, _ = board_of("urban", seed, {"board": {"size": 20}})
    assert board.shape == (20, 20)
    assert board.passable.sum() >= 40
    assert (board.terrain == int(Terrain.ROAD)).any()
    assert ndimage.label(board.passable)[1] == 1


@pytest.mark.parametrize("scenario", CITIES)
def test_full_size_city_world_builds(scenario):
    world = World(load_config(scenario), 0)
    assert world.board.shape == (256, 256)
    assert world.board.passable[world.pos]
    assert world.board.terrain[world.goal] not in (int(Terrain.FLOOR), int(Terrain.DOOR))


# 배치 ------------------------------------------------------------------------------


def test_score_features_mark_what_they_say():
    cfg, world = small_world("urban", 0, ["ied"])
    start = np.ones(world.board.shape, dtype=bool)
    maps = ScoreMaps(world.board, cfg, world.goal, start, np.random.default_rng(0))
    terrain = world.board.terrain
    assert (terrain[maps.feature("indoor") > 0] == int(Terrain.FLOOR)).all()
    assert (terrain[maps.feature("door") > 0] == int(Terrain.DOOR)).all()
    junction = maps.feature("junction") > 0
    assert junction.any()
    assert np.isin(terrain[junction], (int(Terrain.ROAD), int(Terrain.ALLEY))).all()
    corners = np.argwhere(maps.feature("corner") > 0)
    assert len(corners) > 0
    wall = terrain == int(Terrain.WALL)
    h, w = wall.shape
    for r, c in corners.tolist():
        side = [wall[y, x] for y, x in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)) if 0 <= y < h and 0 <= x < w]
        assert not any(side)


def test_cross_section_is_the_short_way_across():
    walkable = np.zeros((9, 20), dtype=bool)
    walkable[3:6, :] = True
    line = _cross_section(walkable, (4, 7), 5)
    assert sorted(map(tuple, line.tolist())) == [(3, 7), (4, 7), (5, 7)]
    assert _cross_section(np.ones((20, 20), dtype=bool), (4, 7), 5) is None


def test_rubble_cuts_the_street_from_edge_to_edge():
    cfg, world = small_world("urban", 2, ["rubble"])
    rubble = layer_named(world, "rubble")
    assert rubble.truth.any()
    walkable = np.isin(world.board.terrain, (int(Terrain.ROAD), int(Terrain.ALLEY)))
    assert walkable[rubble.truth].all()
    # 더미 양옆 줄은 건물이나 판 끝에서 끝난다
    labels, count = ndimage.label(rubble.truth)
    for i in range(1, count + 1):
        rr, cc = np.nonzero(labels == i)
        assert rr.min() == rr.max() or cc.min() == cc.max(), "곧은 줄이어야 틈이 없다"


def full_city(names):
    """큰 판. 높은 건물이 있어야 하는 위험을 시험한다."""
    cfg = load_config("urban")
    cfg["hazards"] = [h for h in cfg["hazards"] if h["name"] in names]
    return cfg, World(cfg, 1)


def test_snipers_stand_on_tall_buildings():
    cfg, world = full_city(["sniper"])
    sniper = layer_named(world, "sniper")
    assert len(sniper.pos)
    for r, c in sniper.pos.tolist():
        assert world.board.terrain[r, c] == int(Terrain.WALL)
        assert world.board.building_height_m[r, c] >= 30.0


# 시야 ------------------------------------------------------------------------------


def flat_board(n=30):
    cfg = load_config("urban", {"board": {"size": n}, "city": {"building_share": 0.0, "plaza_share": 1.0}})
    board = generate_urban(cfg, make_streams(0).terrain)
    board.height_m[:] = 0.0
    board.terrain[:] = int(Terrain.ROAD)
    board.side_cover[:] = 0.0
    board.top_cover[:] = 0.0
    board.building_height_m[:] = 0.0
    board.move_cost[:] = 1.0
    return board


def add_wall(board, rows, cols, height):
    board.terrain[rows, cols] = int(Terrain.WALL)
    board.side_cover[rows, cols] = 1.0
    board.building_height_m[rows, cols] = height
    board.move_cost[rows, cols] = np.inf


def test_person_on_the_street_cannot_see_past_a_wall():
    board = flat_board()
    add_wall(board, slice(None), 15, 10.0)
    assert not line_of_sight(board, (10, 5), (10, 25), 1.7, 2)
    assert not Viewshed(board, 90.0, 1.7, 2).compute((10, 5))[10, 25]


def test_roof_sees_over_a_low_wall_but_not_a_tall_one():
    board = flat_board()
    add_wall(board, 10, 2, 30.0)
    add_wall(board, slice(None), 15, 6.0)
    roof = Viewshed(board, 90.0, 1.7, 2, from_roof=True).compute((10, 2))
    assert roof[10, 25], "낮은 벽 너머를 내려다본다"
    assert roof[12, 10]

    add_wall(board, slice(None), 15, 40.0)
    roof = Viewshed(board, 90.0, 1.7, 2, from_roof=True).compute((10, 2))
    assert not roof[10, 25], "더 높은 벽은 넘지 못한다"


def test_roof_cannot_see_under_a_roof():
    board = flat_board()
    add_wall(board, 10, 2, 30.0)
    board.top_cover[10, 12] = 1.0
    roof = Viewshed(board, 90.0, 1.7, 2, from_roof=True).compute((10, 2))
    assert not roof[10, 12]
    assert roof[10, 11]


def test_sniper_fire_uses_the_roof_view():
    cfg, world = full_city(["sniper"])
    sniper = layer_named(world, "sniper")
    assert sniper.spec.viewer_height is ViewerHeight.HIGH
    spot = tuple(int(v) for v in sniper.pos[0])
    shed = Viewshed(world.board, sniper.spec.range_m, 1.7, 2, from_roof=True).compute(spot)
    assert np.array_equal(np.flatnonzero(shed), sniper._covered(spot))
    ground = Viewshed(world.board, sniper.spec.range_m, 1.7, 2).compute(spot)
    assert shed.sum() > ground.sum()


# 잔해 ------------------------------------------------------------------------------


def test_block_kind_is_supported():
    raw = dict(name="x", visibility="NEAR", shape="POINT", dynamics="STATIC", damage="BLOCK", severity=1)
    assert _layer_kind(HazardSpec.from_config(raw)) == "block"


def test_rubble_is_not_in_the_public_view_before_it_is_seen():
    cfg, world = small_world("urban", 2, ["rubble"])
    view = world.public_view()
    assert view.known_blocked is None
    assert world.known_cost is world.board.move_cost


def test_rubble_stops_the_agent_without_hurting_it():
    cfg, world = small_world("urban", 2, ["rubble"])
    rubble = layer_named(world, "rubble")
    r, c = world.pos
    next_cell = next(
        (r + dr, c + dc)
        for dr, dc in ((0, 1), (0, -1), (1, 0), (-1, 0))
        if world.board.passable[r + dr, c + dc]
    )
    rubble.truth[next_cell] = True
    world.set_path([next_cell])
    hp = world.hp
    world.tick()
    assert world.pos == (r, c)
    assert world.path == []
    assert world.hp == hp
    assert world.outcome is Outcome.RUNNING


def test_seen_rubble_changes_the_known_map_and_the_observation():
    cfg, world = small_world("urban", 2, ["rubble"])
    rubble = layer_named(world, "rubble")
    r, c = world.pos
    target = next(
        (r + dr, c + dc)
        for dr, dc in ((0, 1), (0, -1), (1, 0), (-1, 0))
        if world.board.passable[r + dr, c + dc]
    )
    rubble.truth[target] = True
    builder = ObservationBuilder(world.board, cfg)
    before = builder.build(world.public_view())
    events = world.tick()
    assert events.discovered >= 1
    assert world.known_blocked[target]
    assert np.isinf(world.known_cost[target])
    assert np.isfinite(world.board.move_cost[target])
    after = builder.build(world.public_view())
    half = cfg["obs"]["local_size"] // 2
    local = (target[0] - r + half, target[1] - c + half)
    assert after["local"][COST_CHANNEL][local] == 1.0
    assert before["local"][COST_CHANNEL][local] < 1.0
    # 아직 못 본 잔해는 지도에 없다
    unseen = rubble.truth & ~rubble.known
    assert not world.known_blocked[unseen].any()


def test_oracle_never_enters_rubble():
    cfg, world = small_world("urban", 2, ["rubble"])
    oracle = Oracle(cfg, 2)
    plan = oracle.plan()
    assert plan is not None
    fresh = World(cfg, 2)
    play_plan(fresh, plan)
    rubble = layer_named(fresh, "rubble")
    assert fresh.outcome is Outcome.SUCCESS
    assert not any(rubble.truth[cell] for cell in fresh.trail)


def test_solver_says_no_at_once_when_rubble_walls_off_the_goal():
    cfg, world = small_world("urban", 2, ["rubble"])
    rubble = layer_named(world, "rubble")
    gr, gc = world.goal
    h, w = world.board.shape
    ring = np.zeros((h, w), dtype=bool)
    ring[max(0, gr - 2) : min(h, gr + 3), max(0, gc - 2) : min(w, gc + 3)] = True
    ring[max(0, gr - 1) : min(h, gr + 2), max(0, gc - 1) : min(w, gc + 2)] = False
    rubble.truth[ring] = True
    solver = Solver(world.board, world.zone, world.layers, world.max_ticks, world.mode, world.goal, world.graph)
    assert not solver._connected_to_goal(world.pos)
    assert not solver.solvable(State(0, world.pos, world.max_hp, 0.0))
    assert solver._search(State(0, world.pos, world.max_hp, 0.0), False) is None


def test_candidates_learn_rubble_and_keep_it_out_of_reach():
    env = AriadneEnv("urban", {k: v for k, v in small_world("urban", 2, ["rubble"])[0].items() if k != "scenario"})
    obs, info = env.reset(seed=2)
    assert isinstance(env.candidates, ForwardCandidates)
    rubble = layer_named(env.world, "rubble")
    r, c = env.world.pos
    rr, cc = np.nonzero(rubble.truth)
    rubble.known[rr, cc] = True
    env.world._update_known_map()
    obs, info = env._observe()
    assert env.candidates.blocked_seen == int(rubble.truth.sum())
    assert not env.candidates.reachable[rubble.truth].any()
    assert np.isinf(info["move_cost"][rubble.truth]).all()
    cells = info["candidates"][info["action_mask"]]
    assert not rubble.truth[cells[:, 0], cells[:, 1]].any()
    assert np.isfinite(env.candidates.to_goal[r, c])


def test_greedy_gets_home_around_rubble_it_finds_on_the_way():
    env = AriadneEnv("urban", {k: v for k, v in small_world("urban", 3, ["rubble"])[0].items() if k != "scenario"})
    agent = Greedy(env.cfg)
    obs, info = env.reset(seed=3)
    done = False
    while not done:
        obs, _, done, _, info = env.step(agent.act(obs, info))
    assert env.world.outcome is Outcome.SUCCESS
    rubble = layer_named(env.world, "rubble")
    assert not any(rubble.truth[cell] for cell in env.world.trail)


# 위험 전개 -------------------------------------------------------------------------


def test_scheduled_field_fades_on_schedule():
    raw = dict(
        name="hot", visibility="HIDDEN", shape="FIELD", dynamics="SCHEDULED", damage="CUMULATIVE",
        severity=4, damage_per_tick=10.0, half_life_ticks=10.0, patch_radius_m=30.0,
    )
    spec = HazardSpec.from_config(raw)
    assert spec.dynamics is Dynamics.SCHEDULED and _layer_kind(spec) == "field"
    board = flat_board()
    layer = FieldLayer(spec, board, np.array([[15, 15]]), np.random.default_rng(0))
    start = float(layer.truth[15, 15])
    for _ in range(10):
        layer.evolve()
    assert float(layer.truth[15, 15]) == pytest.approx(start / 2.0, rel=1e-4)


def test_scheduled_field_does_not_depend_on_the_rng():
    raw = dict(
        name="hot", visibility="HIDDEN", shape="FIELD", dynamics="SCHEDULED", damage="CUMULATIVE",
        severity=4, half_life_ticks=10.0, patch_radius_m=30.0,
    )
    board = flat_board()
    a = FieldLayer(HazardSpec.from_config(raw), board, np.array([[15, 15]]), np.random.default_rng(0))
    b = FieldLayer(HazardSpec.from_config(raw), board, np.array([[15, 15]]), np.random.default_rng(99))
    for _ in range(5):
        a.evolve(), b.evolve()
    assert np.array_equal(a.truth, b.truth)


def test_gas_passes_doors_but_not_walls():
    raw = dict(
        name="gas", visibility="HIDDEN", shape="FIELD", dynamics="SPREAD", damage="CUMULATIVE",
        severity=3, spread={"rate": 0.4, "source_strength": 1.0, "source_ticks": 100},
    )
    board = flat_board()
    add_wall(board, slice(None), 15, 10.0)
    board.terrain[10, 15] = int(Terrain.DOOR)
    layer = FieldLayer(HazardSpec.from_config(raw), board, np.array([[10, 12]]), np.random.default_rng(0))
    for _ in range(60):
        layer.evolve()
    assert layer.truth[10, 15] > 0.0
    assert layer.truth[10, 16] > 0.0
    wall = board.terrain == int(Terrain.WALL)
    assert (layer.truth[wall] == 0.0).all()


def test_visible_fire_is_seen_from_afar():
    cfg, world = small_world("radiation", 1, ["fire"])
    fire = layer_named(world, "fire")
    assert fire.spec.visibility.name == "VISIBLE"
    world.tick()
    seen = world.public_view().field_estimate
    visible_fire = world.view & (fire.truth > 0.01)
    if visible_fire.any():
        assert (seen[visible_fire] > 0.0).all()


def test_close_enemy_range_counts_alleys_as_tight_ground():
    cfg, world = small_world("urban", 0, ["patrol"])
    patrol = layer_named(world, "patrol")
    assert isinstance(patrol, EnemyLayer)
    terrain = world.board.terrain
    alley = tuple(int(v) for v in np.argwhere(terrain == int(Terrain.ALLEY))[0])
    road = tuple(int(v) for v in np.argwhere(terrain == int(Terrain.ROAD))[0])
    floor = tuple(int(v) for v in np.argwhere(terrain == int(Terrain.FLOOR))[0])
    assert patrol._range_m(alley) == pytest.approx(60.0)
    assert patrol._range_m(floor) == pytest.approx(60.0)
    assert patrol._range_m(road) == pytest.approx(20.0)


# 숨은 정보 -------------------------------------------------------------------------


@pytest.mark.parametrize("scenario,names", [
    ("urban", ["rubble"]),
    ("urban", ["ied"]),
    ("urban", ["sniper"]),
    ("radiation", ["hot_zone"]),
    ("radiation", ["fallout"]),
])
def test_observation_ignores_hidden_city_hazards(scenario, names):
    """숨은 난수만 바꾼 두 판은 발견하기 전까지 관측이 같아야 한다."""
    cfg, _ = small_world(scenario, 0, names)
    cfg = dict(cfg)
    cfg.pop("spawn")
    cfg["goal"] = {"min_distance_m": 90.0, "edge_margin_m": 30.0}
    # 출발지를 먼저 뽑는 판이라 출발 구역을 쓰는 길목 점수는 뺀다. 소리 힌트와 사전 지도는
    # 공개 정보이므로 빼고, 작은 판에도 위험이 놓이도록 수를 늘린다.
    far = {"placement": {"type": "scatter"}, "patch_radius_m": 60.0, "spawn_clearance_m": 120.0, "detect_radius_m": 20.0}
    tweaks = {
        "rubble": {"count_per_km2": 400.0, "detect_radius_m": 3.0},
        "ied": {"count_per_km2": 400.0},
        "sniper": {"count_per_km2": 100.0, "placement": {"type": "rooftop", "min_height_m": 6.0, "min_gap_m": 12.0}},
        "hot_zone": far,
        "fallout": far,
    }
    hazards = []
    for raw in cfg["hazards"]:
        raw = {k: v for k, v in raw.items() if k not in ("prior_map", "hint")}
        raw.update(tweaks[raw["name"]])
        if (raw.get("placement") or {}).get("weights"):
            raw["placement"] = {**raw["placement"], "weights": {"junction": 1.0}}
        hazards.append(raw)
    cfg["hazards"] = hazards
    a = World(cfg, 4, hidden_seed=101)
    b = World(cfg, 4, hidden_seed=202)
    assert any(not np.array_equal(x.truth, y.truth) for x, y in zip(a.layers, b.layers))
    builder_a, builder_b = ObservationBuilder(a.board, cfg), ObservationBuilder(b.board, cfg)
    a.set_subgoal(a.goal)
    b.set_subgoal(b.goal)
    for _ in range(40):
        obs_a, obs_b = builder_a.build(a.public_view()), builder_b.build(b.public_view())
        for key in obs_a:
            assert np.array_equal(obs_a[key], obs_b[key])
        ev_a, ev_b = a.tick(), b.tick()
        if ev_a.discovered or ev_b.discovered or ev_a.damage != ev_b.damage or a.done or b.done:
            break


# 끝까지 -----------------------------------------------------------------------------


@pytest.mark.parametrize("scenario", CITIES)
@pytest.mark.parametrize("seed", range(3))
def test_oracle_plan_survives_the_real_city(scenario, seed):
    cfg, _ = small_world(scenario, seed)
    oracle = Oracle(cfg, seed)
    plan = oracle.plan()
    assert plan is not None
    world = World(cfg, seed)
    play_plan(world, plan)
    assert world.outcome is Outcome.SUCCESS
    assert world.hp == pytest.approx(plan.final_hp)


@pytest.mark.parametrize("scenario", CITIES)
def test_city_views_can_be_drawn(scenario):
    import matplotlib.pyplot as plt

    setup_font()
    cfg, world = small_world(scenario, 1)
    world.tick()
    for view in ("terrain", "oracle", "agent"):
        fig, ax = plt.subplots()
        draw_view(ax, world, view)
        plt.close(fig)


def test_block_layer_is_a_layer_of_its_own():
    cfg, world = small_world("urban", 2, ["rubble"])
    assert isinstance(layer_named(world, "rubble"), BlockLayer)
    assert world.blocks == [layer_named(world, "rubble")]
