"""적, 드론, 포격. 판정이 신의 표와 같고 에이전트와 무관하게 전개되는지 본다."""

import numpy as np
import pytest

from ariadne_nav.config import load_config
from ariadne_nav.core.board import Terrain
from ariadne_nav.core.world import Outcome, World
from ariadne_nav.hazards.layers import _check_supported, build_layers
from ariadne_nav.hazards.model import HazardSpec
from ariadne_nav.hazards.threats import (
    AttackDroneLayer,
    EnemyLayer,
    ReconDroneLayer,
    ShellingLayer,
    ThreatLayer,
    speed_in_cells,
)
from ariadne_nav.rng import make_streams
from ariadne_nav.sensing.belief import TrackBelief


def small(scenario="retreat", **over):
    base = {
        "board": {"size": 48},
        "max_ticks": 160,
        "spawn": {"min_goal_distance_m": 250.0, "max_goal_distance_m": 420.0},
        "action": {"reach_m": 120.0},
        "escape": {"hop_ticks": 20},
        "goal": {"edge_margin_m": 60.0},
    }
    if scenario == "cbrn":
        base["spawn"] = {"min_goal_distance_m": 500.0, "max_goal_distance_m": 900.0}
        base["action"] = {"reach_m": 240.0}
    base.update(over)
    cfg = load_config(scenario, base)
    # 작은 판에도 위협이 들어가도록 밀도를 올린다
    cfg["hazards"] = [dict(h) for h in cfg["hazards"]]
    for h in cfg["hazards"]:
        if h["name"] in ("ambush", "patrol", "recon_drone"):
            h["count_per_km2"] = h["count_per_km2"] * 6
    return cfg


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("scenario", ["retreat", "cbrn"])
def test_threats_unfold_the_same_for_any_agent(scenario, seed):
    cfg = small(scenario)
    a, b = World(cfg, seed), World(cfg, seed)
    target = tuple(int(x) for x in np.argwhere(b.reachable)[0])
    b.set_subgoal(target)
    for _ in range(25):
        if a.done or b.done:
            break
        a.tick()
        b.tick()
        for left, right in zip(a.layers, b.layers):
            if isinstance(left, EnemyLayer):
                assert np.array_equal(left.pos, right.pos)
                assert np.array_equal(left.firing, right.firing)
            elif isinstance(left, ReconDroneLayer):
                assert np.array_equal(left.cells, right.cells)
            elif isinstance(left, AttackDroneLayer):
                assert left.firing == right.firing
            elif isinstance(left, ShellingLayer):
                assert left.roll == right.roll


@pytest.mark.parametrize("seed", range(4))
def test_hits_and_strike_cells_always_agree(seed):
    """World의 판정과 신의 표가 다르면 신의 계획이 World에서 죽는다."""
    cfg = small()
    cfg["hazards"] = [dict(h) for h in cfg["hazards"]]
    for h in cfg["hazards"]:
        if "death_prob" in h:
            h["death_prob"] = 0.5
    world = World(cfg, seed)
    h, w = world.board.shape
    rng = np.random.default_rng(seed)
    checked = 0
    for _ in range(30):
        for layer in world.layers:
            layer.evolve()
            if not isinstance(layer, ThreatLayer):
                continue
            struck = set(layer.strike_cells().tolist())
            sample = list(struck)[:60] + rng.integers(0, h * w, 60).tolist()
            for flat in sample:
                cell = (flat // w, flat % w)
                assert layer.hits(cell) == (flat in struck)
                checked += 1
    assert checked > 1000


def test_ground_enemies_respect_the_speed_limit():
    for scenario in ("retreat", "cbrn"):
        cfg = load_config(scenario)
        tick_s = float(cfg["board"]["tick_s"])
        for raw in cfg["hazards"]:
            spec = HazardSpec.from_config(raw)
            if spec.dynamics.name == "MOVE" and spec.viewer_height.name == "GROUND":
                cells = spec.speed_mps * tick_s / float(cfg["board"]["cell_m"])
                assert cells <= 0.7 + 1e-9, spec.name


def test_moving_enemy_stays_on_passable_ground():
    cfg = small()
    world = World(cfg, 1)
    enemy = next(l for l in world.layers if isinstance(l, EnemyLayer) and l.spec.dynamics.name == "MOVE")
    start = enemy.pos.copy()
    for _ in range(120):
        enemy.evolve()
        assert world.board.passable[enemy.pos[:, 0], enemy.pos[:, 1]].all()
        assert enemy.truth.sum() <= len(enemy.pos)
    assert not np.array_equal(start, enemy.pos)


def test_enemy_range_depends_on_profile_and_ground(cfg_board_open_forest):
    board = cfg_board_open_forest
    raw = {
        "name": "e", "visibility": "HIDDEN", "shape": "POINT", "dynamics": "STATIC", "damage": "LETHAL_PROB",
        "onset": "PRESENT", "severity": 4, "range_m": 100.0, "death_prob": 1.0,
    }
    rng = np.random.default_rng(0)
    cells = np.array([[2, 2]])
    for profile, on_open, on_forest in (("CLOSE", 50.0, 150.0), ("MID", 100.0, 100.0), ("LONG", 150.0, 50.0)):
        enemy = EnemyLayer(HazardSpec.from_config({**raw, "profile": profile}), board, cells, rng, 5.0, 2)
        assert enemy._range_m((2, 2)) == pytest.approx(on_open)
        assert enemy._range_m((2, 12)) == pytest.approx(on_forest)


def test_wall_stops_enemy_fire(wall_board):
    raw = {
        "name": "e", "visibility": "HIDDEN", "shape": "POINT", "dynamics": "STATIC", "damage": "LETHAL_PROB",
        "onset": "PRESENT", "severity": 4, "range_m": 150.0, "death_prob": 1.0,
    }
    enemy = EnemyLayer(HazardSpec.from_config(raw), wall_board, np.array([[10, 3]]), np.random.default_rng(0), 5.0, 2)
    enemy.evolve()
    assert enemy.hits((10, 8))
    assert not enemy.hits((10, 12))


def test_drone_cannot_see_under_trees():
    cfg = small()
    world = World(cfg, 2)
    recon = next(l for l in world.layers if isinstance(l, ReconDroneLayer))
    w = world.board.shape[1]
    assert (world.board.top_cover >= 1.0).any()
    for _ in range(20):
        recon.evolve()
        flat = recon.view_cells()
        assert flat.size
        assert recon.open_sky.ravel()[flat].all()
        for cell in ((f // w, f % w) for f in flat[:20].tolist()):
            assert recon.in_view(cell)


def test_recon_drone_alone_does_no_harm():
    cfg = small()
    world = World(cfg, 2)
    recon = next(l for l in world.layers if isinstance(l, ReconDroneLayer))
    assert recon.strike_cells().size == 0
    assert not recon.hits(tuple(int(x) for x in recon.cells[0]))


def test_attack_drone_only_hits_inside_the_spotter_view():
    cfg = small()
    world = World(cfg, 2)
    attack = next(l for l in world.layers if isinstance(l, AttackDroneLayer))
    attack.firing = True
    outside = np.flatnonzero(~np.isin(np.arange(world.board.move_cost.size), attack.spotter.view_cells()))[0]
    w = world.board.shape[1]
    assert not attack.hits((int(outside) // w, int(outside) % w))
    assert attack.strike_cells().size == attack.spotter.view_cells().size
    attack.firing = False
    assert attack.strike_cells().size == 0


def test_shelling_only_lands_in_watched_cells():
    cfg = small()
    world = World(cfg, 3)
    shell = next(l for l in world.layers if isinstance(l, ShellingLayer))
    watch = next(l for l in world.layers if l.spec.name == "watch")
    assert (watch.truth > 0).any()
    shell.roll = shell.spec.death_prob * 0.5
    flat = shell.strike_cells()
    assert flat.size
    assert (watch.truth.ravel()[flat] > 0.5 - 1e-6).all()
    shell.roll = shell.spec.death_prob * 1.5
    assert shell.strike_cells().size == 0


def test_lethal_hit_ends_the_episode_with_its_own_outcome():
    cfg = small()
    world = World(cfg, 0)
    enemy = next(l for l in world.layers if isinstance(l, EnemyLayer))
    enemy.spec.death_prob = 1.0
    enemy.pos[0] = world.pos
    enemy.evolve = lambda: enemy.firing.fill(True)
    world.tick()
    assert world.outcome is Outcome.DEAD_LETHAL
    assert world.killer == enemy.spec.name


def test_reactive_hazards_are_still_refused():
    raw = {
        "name": "chaser", "visibility": "NEAR", "shape": "POINT", "dynamics": "REACTIVE",
        "damage": "LETHAL_PROB", "onset": "PRESENT", "severity": 4,
    }
    with pytest.raises(NotImplementedError):
        _check_supported(HazardSpec.from_config(raw))


def test_speed_conversion_uses_tick_length(cfg_board_open_forest):
    spec = HazardSpec.from_config({
        "name": "e", "visibility": "HIDDEN", "shape": "POINT", "dynamics": "MOVE", "damage": "LETHAL_PROB",
        "onset": "PRESENT", "severity": 4, "speed_mps": 2.0,
    })
    assert speed_in_cells(spec, cfg_board_open_forest, 5.0) == pytest.approx(1.0)


class TestTrackBelief:
    def test_moving_threat_fades_and_is_forgotten(self):
        b = TrackBelief((20, 20), 0.5, 3)
        assert b.sight(np.array([5]), np.array([5])) == 1
        assert b.prob[5, 5] == 1.0 and b.confirmed[5, 5] and b.reach[5, 7] == 1.0
        b.fade()
        assert b.prob[5, 5] == pytest.approx(0.5)
        assert not b.confirmed[5, 5]
        assert b.reach[5, 7] == pytest.approx(0.5)
        for _ in range(6):
            b.fade()
        assert b.prob[5, 5] == 0.0 and not b.tracks and b.reach.max() == 0.0

    def test_fixed_threat_is_not_forgotten(self):
        b = TrackBelief((20, 20), 1.0, 3)
        b.sight(np.array([5]), np.array([5]))
        for _ in range(10):
            b.fade()
        assert b.prob[5, 5] == 1.0 and b.confirmed[5, 5]

    def test_seeing_the_same_threat_again_is_not_new(self):
        b = TrackBelief((20, 20), 0.9, 3)
        assert b.sight(np.array([5]), np.array([5])) == 1
        assert b.sight(np.array([6]), np.array([6])) == 0
        assert b.sight(np.array([15]), np.array([15])) == 1

    def test_reach_mask_hides_covered_cells(self):
        mask = np.ones((20, 20), dtype=bool)
        mask[5, 7] = False
        b = TrackBelief((20, 20), 0.9, 3, mask)
        b.sight(np.array([5]), np.array([5]))
        assert b.reach[5, 7] == 0.0 and b.reach[5, 6] == 1.0

    def test_hint_only_raises_probability(self):
        b = TrackBelief((20, 20), 0.9, 3)
        b.prob[2, 2] = 0.8
        b.hint(np.array([2, 3]), np.array([2, 3]), 0.4)
        assert b.prob[2, 2] == pytest.approx(0.8) and b.prob[3, 3] == pytest.approx(0.4)
        assert not b.confirmed.any() and b.reach.max() == 0.0


def test_layers_can_be_built_without_knowing_the_spawn():
    cfg = small()
    world = World(cfg, 0)
    streams = make_streams(0, attempt=1)
    start = np.zeros(world.board.shape, dtype=bool)
    start[:12, :12] = world.board.passable[:12, :12]
    layers = build_layers(cfg, world.board, None, streams, world.goal, start)
    assert len(layers) == len(cfg["hazards"])
    assert world.board.terrain[0, 0] in {int(t) for t in Terrain}
