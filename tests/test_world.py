import numpy as np
import pytest

from ariadne_nav.config import load_config
from ariadne_nav.core.board import Terrain
from ariadne_nav.core.world import Outcome, World
from ariadne_nav.hazards.layers import FieldLayer, PointLayer


def quiet(overrides=None):
    base = {"hazards": [], "board": {"size": 32}}
    base.update(overrides or {})
    return load_config("step1_demo", base)


def field_truths(world):
    return [layer.truth.copy() for layer in world.layers if isinstance(layer, FieldLayer)]


def test_hazard_evolution_does_not_depend_on_the_agent():
    cfg = load_config("step1_demo", {"zone": {"outside_damage": [0.0, 0.0, 0.0]}, "agent": {"max_hp": 1e9}})
    cfg["hazards"] = [h for h in cfg["hazards"] if h["shape"] == "FIELD"]
    still = World(cfg, 7)
    moving = World(cfg, 7)
    for i in range(30):
        if i % 5 == 0:
            spot = tuple(int(x) for x in np.argwhere(moving.reachable)[i * 37 % moving.reachable.sum()])
            moving.set_subgoal(spot)
        still.tick()
        moving.tick()
        for a, b in zip(field_truths(still), field_truths(moving)):
            assert np.array_equal(a, b)
    assert still.pos != moving.pos


def test_same_seed_replays_exactly():
    cfg = load_config("step1_demo")
    a, b = World(cfg, 11), World(cfg, 11)
    assert a.pos == b.pos
    for layer_a, layer_b in zip(a.layers, b.layers):
        assert np.array_equal(layer_a.truth, layer_b.truth)
    assert a.zone.circles == b.zone.circles


def test_agent_spawns_on_passable_cell_inside_zone():
    for seed in range(20):
        w = World(quiet(), seed)
        assert w.board.passable[w.pos]
        assert w.zone.current_mask(0)[w.pos] or not (w.reachable & w.zone.current_mask(0)).any()


def test_time_follows_move_cost():
    """1칸에 1.5틱이 드는 땅에서는 3틱에 2칸을 간다."""
    w = World(quiet(), 2)
    w.board.move_cost[:] = 1.5
    r, c = w.pos
    w.path = [(r, c + 1), (r, c + 2), (r, c + 3)] if c + 3 < 32 else [(r, c - 1), (r, c - 2), (r, c - 3)]
    w.tick()
    assert w.pos == (r, c)
    w.tick()
    assert w.pos != (r, c) and abs(w.pos[1] - c) == 1
    w.tick()
    assert abs(w.pos[1] - c) == 2


def test_diagonal_step_takes_longer():
    w = World(quiet(), 2)
    w.board.move_cost[:] = 1.0
    r, c = 10, 10
    w.pos = (r, c)
    w.path = [(r + 1, c + 1)]
    w.tick()
    assert w.pos == (r, c)
    w.tick()
    assert w.pos == (r + 1, c + 1)


def test_walking_onto_mine_kills_in_that_tick():
    cfg = load_config("step1_demo", {"board": {"size": 32}})
    cfg["hazards"] = [h for h in cfg["hazards"] if h["shape"] == "POINT"]
    w = World(cfg, 3)
    w.board.move_cost[:] = 1.0
    layer = w.layers[0]
    r, c = w.pos
    nxt = (r, c + 1) if c + 1 < 32 else (r, c - 1)
    layer.truth[nxt] = True
    w.path = [nxt]
    w.tick()
    assert w.outcome is Outcome.DEAD_INSTANT and w.hp == 0.0


def test_order_is_hazard_then_move_then_damage_then_sensing():
    """위험이 먼저 번진 뒤 옮겨 간 칸의 농도로 피해를 받는다."""
    cfg = load_config("step1_demo", {"board": {"size": 32}})
    cfg["hazards"] = [h for h in cfg["hazards"] if h["name"] == "hidden_gas"]
    w = World(cfg, 3)
    w.board.move_cost[:] = 1.0
    layer = w.layers[0]
    layer.rate, layer.decay = 0.0, 0.0
    r, c = w.pos
    nxt = (r, c + 1) if c + 1 < 32 else (r, c - 1)
    layer.truth[:] = 0.0
    layer.truth[nxt] = 0.5
    layer.sources = np.zeros((0, 2), dtype=np.int64)
    w.path = [nxt]
    events = w.tick()
    assert w.pos == nxt
    assert events.damage == pytest.approx(0.5 * layer.spec.damage_per_tick)


def test_outside_zone_takes_damage_and_inside_does_not():
    w = World(quiet(), 5)
    inside = w.zone.current_mask(1)
    w.pos = tuple(int(x) for x in np.argwhere(inside)[0])
    assert w.tick().damage == 0.0
    outside = np.argwhere(~w.zone.current_mask(2))
    w.pos = tuple(int(x) for x in outside[0])
    assert w.tick().damage == w.zone.outside_damage(w.t)


def test_death_outside_zone_is_recorded():
    w = World(quiet({"agent": {"max_hp": 1.5}}), 5)
    w.pos = tuple(int(x) for x in np.argwhere(~w.zone.current_mask(1))[0])
    w.tick()
    w.tick()
    assert w.outcome is Outcome.DEAD_ZONE


def test_survival_needs_to_end_inside_last_circle():
    cfg = quiet({"agent": {"max_hp": 1e9}})
    w = World(cfg, 5)
    final = w.zone.current_mask(w.zone.end_tick)
    w.pos = tuple(int(x) for x in np.argwhere(final)[0])
    while not w.done:
        w.tick()
    assert w.outcome is Outcome.SUCCESS

    w = World(cfg, 5)
    w.pos = tuple(int(x) for x in np.argwhere(~final)[0])
    while not w.done:
        w.tick()
    assert w.outcome is Outcome.ENDED_OUTSIDE


def test_goal_mode_success_and_timeout():
    cfg = quiet({"mode": "goal", "zone": {"type": "none"}, "goal": {"min_distance_m": 50.0}, "max_ticks": 6})
    w = World(cfg, 1)
    assert w.goal is not None and w.reachable[w.goal]
    w.pos = w.goal
    w.tick()
    assert w.outcome is Outcome.SUCCESS

    w = World(cfg, 1)
    while not w.done:
        w.tick()
    assert w.outcome is Outcome.TIMEOUT


def test_finished_world_refuses_more_ticks():
    w = World(quiet({"max_ticks": 1}), 1)
    w.tick()
    with pytest.raises(RuntimeError):
        w.tick()


def test_visited_and_explored_grow():
    w = World(quiet(), 2)
    spot = tuple(int(x) for x in np.argwhere(w.reachable)[-1])
    w.set_subgoal(spot)
    seen = w.explored.sum()
    for _ in range(10):
        if w.done:
            break
        w.tick()
    assert w.visited.sum() >= 2
    assert w.explored.sum() >= seen
