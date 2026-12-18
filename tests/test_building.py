"""건물 층 생성기와 건물 판의 위험."""

import numpy as np
import pytest
from scipy import ndimage

from ariadne_nav.agents.greedy import Greedy
from ariadne_nav.agents.oracle import Oracle, play_plan
from ariadne_nav.config import load_config
from ariadne_nav.core.board import Terrain
from ariadne_nav.core.moves import MoveGraph
from ariadne_nav.core.world import Outcome, World
from ariadne_nav.env.ariadne_env import AriadneEnv
from ariadne_nav.env.observation import ObservationBuilder
from ariadne_nav.hazards.layers import BlockLayer, FieldLayer, FireLayer
from ariadne_nav.hazards.threats import CollapseLayer
from ariadne_nav.rng import make_streams
from ariadne_nav.terrain.building import generate_building
from ariadne_nav.viz.render import draw_view, setup_font

BUILDINGS = ["fire", "cqb"]


def board_of(scenario, seed, overrides=None):
    cfg = load_config(scenario, overrides)
    return generate_building(cfg, make_streams(seed).terrain), cfg


def world_with(scenario, seed, names=None, overrides=None):
    cfg = load_config(scenario, overrides)
    if names is not None:
        cfg["hazards"] = [h for h in cfg["hazards"] if h["name"] in names]
    return cfg, World(cfg, seed)


def layer_named(world, name):
    return next(layer for layer in world.layers if layer.spec.name == name)


# 판 --------------------------------------------------------------------------------


@pytest.mark.parametrize("scenario", BUILDINGS)
@pytest.mark.parametrize("seed", range(5))
def test_every_cell_is_reachable_from_an_exit(scenario, seed):
    board, _ = board_of(scenario, seed)
    plan = board.floors
    assert 1 <= len(plan.exits) <= 2
    graph = MoveGraph(board.move_cost, board.blocked_steps, board.links)
    times = graph.times(board.move_cost, plan.exits)
    assert np.isfinite(times[board.passable]).all()
    for r, c in plan.exits:
        assert board.terrain[r, c] == int(Terrain.DOOR)
        assert plan.floor_of[r, c] == 0
        # 출입문은 바깥(판 끝이나 마당)에 닿아 있다
        near = [(r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)]
        outside = [cell for cell in near if not (0 <= cell[0] < plan.rows and 0 <= cell[1] < plan.width)]
        yard = [cell for cell in near if cell not in outside and board.terrain[cell] == int(Terrain.GRASS)]
        assert outside or yard


@pytest.mark.parametrize("scenario", BUILDINGS)
@pytest.mark.parametrize("seed", range(4))
def test_floors_are_tiled_side_by_side_with_a_wall_between(scenario, seed):
    board, cfg = board_of(scenario, seed)
    plan = board.floors
    low, high = cfg["building"]["floors"]
    assert low <= plan.count <= high
    assert board.shape == (plan.rows, plan.count * plan.stride - 1)
    for level in range(1, plan.count):
        gap = level * plan.stride - 1
        assert (board.terrain[:, gap] == int(Terrain.WALL)).all()
        assert (plan.floor_of[:, gap] == -1).all()
    rows, cols = np.nonzero(plan.floor_of >= 0)
    level, _, local = plan.local(rows, cols)
    assert np.array_equal(level, plan.floor_of[rows, cols])
    assert local.min() == 0 and local.max() == plan.width - 1


@pytest.mark.parametrize("seed", range(4))
def test_stairs_stack_and_link_neighbouring_floors(seed):
    board, _ = board_of("fire", seed)
    plan = board.floors
    stairs = board.terrain == int(Terrain.STAIRS)
    first = stairs[:, : plan.width]
    assert first.sum() >= 4
    for level in range(plan.count):
        cols = slice(level * plan.stride, level * plan.stride + plan.width)
        assert np.array_equal(stairs[:, cols], first), "계단은 모든 층의 같은 자리에 있다"
    w = board.shape[1]
    low, high = board.links[:, 0], board.links[:, 1]
    assert (high - low == plan.stride).all()
    assert stairs.ravel()[low].all() and stairs.ravel()[high].all()
    assert len(board.links) == first.sum() * (plan.count - 1)
    # 계단이 아니면 층 사이를 오갈 수 없다
    no_stairs = MoveGraph(board.move_cost, board.blocked_steps)
    times = no_stairs.times(board.move_cost, plan.exits)
    assert not np.isfinite(times[plan.floor_of == plan.count - 1]).any()


@pytest.mark.parametrize("scenario", BUILDINGS)
@pytest.mark.parametrize("seed", range(4))
def test_rooms_have_doors_and_walls_block(scenario, seed):
    board, _ = board_of(scenario, seed)
    plan = board.floors
    terrain = board.terrain
    room = (terrain == int(Terrain.FLOOR)) & ~plan.corridor
    labels, count = ndimage.label(room, ndimage.generate_binary_structure(2, 1))
    door = terrain == int(Terrain.DOOR)
    near_door = ndimage.binary_dilation(door, ndimage.generate_binary_structure(2, 1))
    for i in range(1, count + 1):
        assert (near_door & (labels == i)).any(), "방마다 문이 하나 이상 있다"
    assert np.isinf(board.move_cost[terrain == int(Terrain.WALL)]).all()
    assert (board.side_cover[(terrain == int(Terrain.WALL)) | door] == 1.0).all()
    assert (board.top_cover[terrain == int(Terrain.FLOOR)] == 1.0).all()
    assert (board.move_cost[terrain == int(Terrain.STAIRS)] == 2.0).all()


def test_same_seed_same_building():
    a, _ = board_of("fire", 7)
    b, _ = board_of("fire", 7)
    c, _ = board_of("fire", 8)
    assert np.array_equal(a.terrain, b.terrain) and np.array_equal(a.links, b.links)
    assert not np.array_equal(a.terrain, c.terrain) or a.terrain.shape != c.terrain.shape


@pytest.mark.parametrize("seed", range(4))
def test_building_can_shrink_to_debug_size(seed):
    board, _ = board_of("fire", seed, {"building": {"floor_m": 20.0}})
    plan = board.floors
    assert (plan.rows, plan.width) == (20, 20)
    graph = MoveGraph(board.move_cost, board.blocked_steps, board.links)
    assert np.isfinite(graph.times(board.move_cost, plan.exits)[board.passable]).all()


# 출발지와 목표 ---------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(4))
def test_fire_starts_upstairs_and_ends_at_an_exit(seed):
    _, world = world_with("fire", seed)
    plan = world.board.floors
    assert world.goal in plan.exits
    assert plan.floor(world.pos) >= 1
    assert world.board.terrain[world.pos] == int(Terrain.FLOOR) and not plan.corridor[world.pos]


@pytest.mark.parametrize("seed", range(4))
def test_cqb_starts_in_the_yard_and_ends_far_on_the_top_floor(seed):
    _, world = world_with("cqb", seed)
    plan = world.board.floors
    assert plan.yard[world.pos]
    assert world.board.terrain[world.pos] == int(Terrain.GRASS)
    assert plan.floor(world.goal) == plan.count - 1
    times = world.graph.times(world.board.move_cost, plan.exits)
    top = (plan.floor_of == plan.count - 1) & (world.board.terrain == int(Terrain.FLOOR)) & ~plan.corridor
    assert times[world.goal] >= np.median(times[top]) - 1


# 위험 ------------------------------------------------------------------------------


def test_fire_burns_only_fuel_and_is_the_same_every_time():
    _, a = world_with("fire", 3, ["fire"])
    _, b = world_with("fire", 3, ["fire"])
    fa, fb = layer_named(a, "fire"), layer_named(b, "fire")
    assert isinstance(fa, FireLayer)
    for _ in range(120):
        fa.evolve(), fb.evolve()
    assert np.array_equal(fa.truth, fb.truth)
    assert (fa.truth[a.board.terrain == int(Terrain.WALL)] == 0.0).all()
    assert (fa.truth > 0).sum() > 20, "불이 번져야 한다"


def test_fire_burns_out_when_fuel_runs_out():
    _, world = world_with("fire", 3, ["fire"])
    fire = layer_named(world, "fire")
    start = np.argwhere(fire.truth > 0)[0]
    for _ in range(400):
        fire.evolve()
    assert fire.left[tuple(start)] <= 0.0
    assert fire.truth[tuple(start)] < 0.5


def test_fire_climbs_the_stairs():
    _, world = world_with("fire", 0, ["fire"])
    fire = layer_named(world, "fire")
    plan = world.board.floors
    stairs = np.flatnonzero((world.board.terrain == int(Terrain.STAIRS)).ravel() & (plan.floor_of.ravel() == 0))
    fire.truth[:] = 0.0
    fire.truth.reshape(-1)[stairs] = 1.0
    fire.ignite = 0.0
    fire.up_ignite = 1.0
    fire.down_ignite = 0.0
    fire.fuel[:] = np.where(fire.fuel > 0.0, 1.0, 0.0)
    fire.evolve()
    upper = fire.truth.reshape(-1)[stairs + plan.stride]
    assert (upper > 0).all(), "아래층 계단이 타면 위층 계단에 붙는다"


def test_smoke_rises_and_gas_sinks_through_the_stairs():
    cfg, world = world_with("fire", 0, ["fire", "smoke", "toxic_gas"])
    plan = world.board.floors
    smoke, gas = layer_named(world, "smoke"), layer_named(world, "toxic_gas")
    stair = int(world.board.links[0, 0])
    for layer in (smoke, gas):
        layer.truth[:] = 0.0
        layer.feeder = None
        layer.sources = np.zeros((0, 2), dtype=np.int64)
        layer.truth.reshape(-1)[stair + plan.stride] = 0.0
        layer.truth.reshape(-1)[stair] = 1.0 if layer is smoke else 0.0
    gas.truth.reshape(-1)[stair + plan.stride] = 1.0
    smoke.evolve(), gas.evolve()
    assert smoke.truth.reshape(-1)[stair + plan.stride] > 0.0, "연기는 위층으로 올라간다"
    assert gas.truth.reshape(-1)[stair] > 0.0, "무거운 가스는 아래층으로 내려간다"


def test_smoke_comes_from_fire():
    _, world = world_with("fire", 2, ["fire", "smoke"], {"hazard_warmup_ticks": 0})
    fire, smoke = layer_named(world, "fire"), layer_named(world, "smoke")
    assert smoke.feeder is fire
    assert not smoke.truth.any()
    for _ in range(20):
        fire.evolve(), smoke.evolve()
    assert smoke.truth.max() > 0.0


def test_smoke_shrinks_the_view():
    cfg, world = world_with("fire", 2, ["fire", "smoke"])
    smoke = layer_named(world, "smoke")
    clear = world.viewshed.compute(world.pos).sum()
    smoke.truth[world.pos] = 1.0
    world._sense()
    assert world.sight_scale == pytest.approx(0.2)
    assert world.view.sum() < clear
    assert world.public_view().sight_scale == pytest.approx(0.2)


def test_collapse_waits_for_fire_then_strikes_its_area():
    _, world = world_with("fire", 1, ["fire", "collapse"], {"hazard_warmup_ticks": 0})
    fire, collapse = layer_named(world, "fire"), layer_named(world, "collapse")
    assert isinstance(collapse, CollapseLayer)
    spot = tuple(int(v) for v in collapse.spots[0])
    assert collapse.strike_cells().size == 0
    fire.truth[:] = 0.0
    fire.truth[spot] = 1.0
    fire.left[:] = 0.0
    fire.ignite = 0.0
    hit_ticks = []
    for tick in range(30):
        fire.truth[spot] = 1.0
        collapse.evolve()
        if collapse.strike_cells().size:
            hit_ticks.append(tick)
            assert collapse.hits(spot)
    assert hit_ticks and len(hit_ticks) == collapse.duration
    assert hit_ticks[0] + 1 == int(np.ceil(collapse.limit))


def test_locked_doors_are_inner_doors_only():
    _, world = world_with("fire", 4, ["locked_door"])
    locked = layer_named(world, "locked_door")
    assert isinstance(locked, BlockLayer)
    cells = np.argwhere(locked.truth)
    assert len(cells) == 12
    assert (world.board.terrain[locked.truth] == int(Terrain.DOOR)).all()
    for cell in world.board.floors.exits:
        assert not locked.truth[cell]


def test_toxic_gas_is_hidden_and_fire_is_visible():
    _, world = world_with("fire", 0)
    assert layer_named(world, "fire").spec.visibility.name == "VISIBLE"
    assert layer_named(world, "toxic_gas").spec.visibility.name == "HIDDEN"
    assert isinstance(layer_named(world, "toxic_gas"), FieldLayer)


# 관측과 후보 -----------------------------------------------------------------------


def test_floor_number_is_in_the_vector_between_zero_and_one():
    cfg, world = world_with("fire", 0)
    plan = world.board.floors
    obs = ObservationBuilder(world.board, cfg).build(world.public_view())
    assert 0.0 <= obs["vector"].min() and obs["vector"].max() <= 1.0
    assert obs["vector"][4] == pytest.approx(plan.floor(world.pos) / (plan.count - 1))


def test_candidates_reach_the_next_floor_from_the_stairs():
    env = AriadneEnv("fire")
    obs, info = env.reset(seed=0)
    world = env.world
    plan = world.board.floors
    stair = tuple(int(v) for v in np.unravel_index(int(world.board.links[0, 1]), world.board.shape))
    world.pos = stair
    obs, info = env._observe()
    levels = {plan.floor(tuple(int(v) for v in cell)) for cell in info["candidates"][info["action_mask"]]}
    assert levels - {plan.floor(stair)}, "계단 위에서는 다른 층 후보도 고를 수 있어야 한다"
    assert "goal_gap" in info


def test_greedy_gets_out_of_a_calm_building():
    env = AriadneEnv("fire", {"hazards": []})
    agent = Greedy(env.cfg)
    obs, info = env.reset(seed=1)
    done = False
    while not done:
        obs, _, done, _, info = env.step(agent.act(obs, info))
    assert env.world.outcome is Outcome.SUCCESS
    floors = {env.world.board.floors.floor(cell) for cell in env.world.trail}
    assert len(floors) >= 2


# 숨은 정보 -------------------------------------------------------------------------


@pytest.mark.parametrize("scenario,names", [
    ("fire", ["toxic_gas"]),
    ("fire", ["fire", "collapse"]),
    ("fire", ["locked_door"]),
    ("cqb", ["room_enemy"]),
    ("cqb", ["patrol"]),
])
def test_observation_ignores_hidden_building_hazards(scenario, names):
    """숨은 난수만 바꾼 두 판은 발견하기 전까지 관측이 같아야 한다."""
    cfg = load_config(scenario)
    cfg["hazards"] = [{k: v for k, v in h.items() if k != "hint"} for h in cfg["hazards"] if h["name"] in names]
    cfg.pop("spawn")
    if scenario == "cqb":
        for raw in cfg["hazards"]:
            raw["placement"] = {"type": "scatter"}
    a = World(cfg, 3, hidden_seed=11)
    b = World(cfg, 3, hidden_seed=22)
    hidden = [x for x in a.layers if x.spec.visibility.name != "VISIBLE"]
    assert any(not np.array_equal(x.truth, y.truth) for x, y in zip(a.layers, b.layers) if x in hidden)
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


@pytest.mark.parametrize("scenario", BUILDINGS)
@pytest.mark.parametrize("seed", range(3))
def test_oracle_plan_survives_the_real_building(scenario, seed):
    cfg = load_config(scenario)
    plan = Oracle(cfg, seed).plan()
    assert plan is not None
    world = World(cfg, seed)
    play_plan(world, plan)
    assert world.outcome is Outcome.SUCCESS
    assert world.hp == pytest.approx(plan.final_hp)


@pytest.mark.parametrize("scenario", BUILDINGS)
def test_building_views_can_be_drawn(scenario):
    import matplotlib.pyplot as plt

    setup_font()
    _, world = world_with(scenario, 1)
    world.tick()
    for view in ("terrain", "oracle", "agent"):
        fig, ax = plt.subplots()
        draw_view(ax, world, view)
        plt.close(fig)


def test_fire_board_starts_after_the_fire_has_spread():
    """대피는 불이 난 뒤 hazard_warmup_ticks가 지나서 시작한다. 그동안의 전개도 신이 안다."""
    cfg, world = world_with("fire", 2, ["fire", "smoke"])
    calm_cfg, calm = world_with("fire", 2, ["fire", "smoke"], {"hazard_warmup_ticks": 0})
    assert world.t == 0
    assert (layer_named(world, "fire").truth > 0).sum() > (layer_named(calm, "fire").truth > 0).sum()
    assert layer_named(world, "smoke").truth.max() > 0.0


# 집 모양 (CQB) ---------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(4))
def test_house_has_a_yard_downstairs_and_air_upstairs(seed):
    board, cfg = board_of("cqb", seed)
    plan = board.floors
    margin = int(cfg["building"]["yard_m"] / cfg["board"]["cell_m"])
    ground = board.terrain[:, : plan.width]
    assert (ground[:margin, :] == int(Terrain.GRASS)).all()
    assert np.array_equal(plan.yard, board.terrain == int(Terrain.GRASS))
    for level in range(1, plan.count):
        tile = board.terrain[:, level * plan.stride : level * plan.stride + plan.width]
        assert (tile[:margin, :] == int(Terrain.VOID)).all()
    assert np.isinf(board.move_cost[board.terrain == int(Terrain.VOID)]).all()


@pytest.mark.parametrize("seed", range(4))
def test_windows_sit_in_outer_walls_only(seed):
    board, cfg = board_of("cqb", seed)
    plan = board.floors
    margin = int(cfg["building"]["yard_m"] / cfg["board"]["cell_m"])
    windows = np.argwhere(board.terrain == int(Terrain.WINDOW))
    assert len(windows) > 10
    for r, c in windows.tolist():
        _, lr, lc = plan.local(np.array(r), np.array(c))
        assert int(lr) in (margin, plan.rows - 1 - margin) or int(lc) in (margin, plan.width - 1 - margin)
    assert np.isinf(board.move_cost[board.terrain == int(Terrain.WINDOW)]).all()


@pytest.mark.parametrize("seed", range(4))
def test_furniture_blocks_feet_but_keeps_every_room_reachable(seed):
    board, _ = board_of("cqb", seed)
    plan = board.floors
    low = board.terrain == int(Terrain.LOW_FURNITURE)
    tall = board.terrain == int(Terrain.TALL_FURNITURE)
    assert low.sum() > 10 and tall.sum() > 3
    assert np.isinf(board.move_cost[low | tall]).all()
    assert (board.side_cover[tall] == 1.0).all() and (board.side_cover[low] < 1.0).all()
    graph = MoveGraph(board.move_cost, board.blocked_steps, board.links)
    assert np.isfinite(graph.times(board.move_cost, plan.exits)[board.passable]).all()
    # 문과 계단 바로 앞은 비어 있다
    door = board.terrain == int(Terrain.DOOR)
    for r, c in np.argwhere(door).tolist():
        near = [board.terrain[y, x] for y, x in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1))
                if 0 <= y < board.shape[0] and 0 <= x < board.shape[1]]
        assert int(Terrain.LOW_FURNITURE) not in near and int(Terrain.TALL_FURNITURE) not in near


def test_rooms_open_into_each_other_like_a_house():
    board, _ = board_of("cqb", 0)
    plan = board.floors
    rooms = plan.rooms
    shared = 0
    for r, c in np.argwhere(board.terrain == int(Terrain.DOOR)).tolist():
        pairs = (((r - 1, c), (r + 1, c)), ((r, c - 1), (r, c + 1)))
        for a, b in pairs:
            if 0 <= min(a + b) and max(a[0], b[0]) < board.shape[0] and max(a[1], b[1]) < board.shape[1]:
                if rooms[a] and rooms[b] and rooms[a] != rooms[b]:
                    shared += 1
    assert shared >= 5, "방끼리 바로 이어진 문이 있어야 한다"


def flat_room():
    board, cfg = board_of("cqb", 0)
    t = board.terrain
    t[:] = int(Terrain.FLOOR)
    board.side_cover[:] = 0.0
    board.move_cost[:] = 1.0
    board.building_height_m[:] = 0.0
    return board, cfg


def test_low_furniture_hides_what_is_behind_it_but_not_the_view():
    from ariadne_nav.sensing.los import Viewshed

    board, _ = flat_room()
    board.terrain[10, 12] = int(Terrain.LOW_FURNITURE)
    board.side_cover[10, 12] = 0.5
    seen, behind = Viewshed(board, 20.0, 1.7, 2).compute_split((10, 8))
    assert seen[10, 16] and behind[10, 16], "낮은 가구 너머는 보이지만 가려진다"
    assert seen[10, 11] and not behind[10, 11]
    board.terrain[10, 12] = int(Terrain.TALL_FURNITURE)
    board.side_cover[10, 12] = 1.0
    seen, _ = Viewshed(board, 20.0, 1.7, 2).compute_split((10, 8))
    assert not seen[10, 16], "높은 가구는 시야를 막는다"


def enemy_in(board, cell, facing_deg, **extra):
    from ariadne_nav.hazards.model import HazardSpec
    from ariadne_nav.hazards.threats import EnemyLayer

    raw = dict(name="e", visibility="HIDDEN", shape="POINT", dynamics="STATIC", damage="LETHAL_PROB", severity=4,
               range_m=8.0, death_prob=0.5, fov_deg=90.0, shield=0.3, conceal=0.3, detect_prob=1.0, **extra)
    layer = EnemyLayer(HazardSpec.from_config(raw), board, np.array([cell]), np.random.default_rng(0), 1.0, 2)
    layer.facing = np.array([np.deg2rad(facing_deg)])
    return layer


def test_enemy_only_sees_its_cone():
    board, _ = flat_room()
    enemy = enemy_in(board, (15, 15), 0.0)  # 오른쪽(열이 커지는 쪽)을 본다
    enemy.roll[:] = 0.0
    enemy.firing[:] = True
    assert enemy.hits((15, 20))
    assert not enemy.hits((15, 10)), "등 뒤는 못 본다"
    assert not enemy.hits((22, 15)), "옆도 부채꼴 밖이다"


def test_enemy_hits_through_low_cover_less_often():
    board, _ = flat_room()
    board.terrain[15, 18] = int(Terrain.LOW_FURNITURE)
    board.side_cover[15, 18] = 0.5
    enemy = enemy_in(board, (15, 15), 0.0)
    enemy.firing[:] = True
    enemy.roll[:] = 0.2  # 0.5보다 작고 0.5 × 0.3보다 크다
    assert enemy.hits((15, 17))
    assert not enemy.hits((15, 20)), "가구 뒤는 이 틱에 안 맞는다"
    enemy.roll[:] = 0.1
    assert enemy.hits((15, 20))
    assert set(enemy.strike_cells().tolist()) >= {15 * board.shape[1] + 20}


def test_enemy_behind_low_cover_is_harder_to_spot():
    board, _ = flat_room()
    enemy = enemy_in(board, (15, 15), 180.0)
    rr, cc = np.array([15]), np.array([15])
    rng = np.random.default_rng(5)
    found_open = sum(enemy_in(board, (15, 15), 180.0).sense(rr, cc, np.random.default_rng(k), np.array([False])) for k in range(200))
    found_hidden = sum(enemy_in(board, (15, 15), 180.0).sense(rr, cc, np.random.default_rng(k), np.array([True])) for k in range(200))
    assert found_open == 200
    assert 30 < found_hidden < 90


def test_room_enemies_face_a_door():
    _, world = world_with("cqb", 2, ["room_enemy"])
    enemy = layer_named(world, "room_enemy")
    door = world.board.terrain == int(Terrain.DOOR)
    faced = 0
    for i, (r, c) in enumerate(enemy.pos.tolist()):
        seen = np.argwhere(enemy._shed_for((r, c)).compute((r, c)) & door)
        if len(seen):
            dr, dc = (seen - (r, c)).T
            k = int(np.hypot(dr, dc).argmin())
            assert enemy.facing[i] == pytest.approx(np.arctan2(dr[k], dc[k]))
            faced += 1
    assert faced >= 5


def test_patrol_looks_where_it_walks():
    _, world = world_with("cqb", 2, ["patrol"])
    patrol = layer_named(world, "patrol")
    for _ in range(5):
        patrol.evolve()
        assert np.allclose(patrol.facing, patrol.heading)


def test_windows_stop_gas():
    board, cfg = board_of("cqb", 1)
    from ariadne_nav.hazards.layers import FieldLayer
    from ariadne_nav.hazards.model import HazardSpec

    raw = dict(name="g", visibility="HIDDEN", shape="FIELD", dynamics="SPREAD", damage="CUMULATIVE", severity=3)
    layer = FieldLayer(HazardSpec.from_config(raw), board, np.zeros((0, 2), dtype=np.int64), np.random.default_rng(0))
    assert layer.barrier[board.terrain == int(Terrain.WINDOW)].all()


@pytest.mark.parametrize("seed", range(4))
def test_house_has_a_front_and_a_back_staircase(seed):
    board, _ = board_of("cqb", seed)
    plan = board.floors
    stairs = board.terrain[:, : plan.width] == int(Terrain.STAIRS)
    assert ndimage.label(stairs)[1] == 2


def test_stair_check_finds_the_other_staircase():
    from ariadne_nav.eval.detour_check import check_stairs

    results = [check_stairs(("cqb", seed))[1] for seed in range(6)]
    used = [r for r in results if r is not None]
    assert used and any(used)
    calm = load_config("cqb", {"building": {"stairs": 1}})
    oracle = Oracle(calm, 0)
    plan = oracle.plan()
    assert oracle.has_stair_detour(oracle.start, plan, oracle.world_board) is False
