"""숨은 것만 바꾼 두 판의 관측은 같아야 한다."""

import numpy as np
import pytest

from ariadne_nav.config import load_config
from ariadne_nav.core.world import World
from ariadne_nav.env.candidates import SpacedCandidates
from ariadne_nav.env.observation import ObservationBuilder


def hidden_only(names):
    cfg = load_config("step1_demo", {"zone": {"wait_ticks": 200}})
    cfg["hazards"] = [h for h in cfg["hazards"] if h["name"] in names]
    return cfg


@pytest.mark.parametrize("names", [("mine",), ("hidden_gas",), ("mine", "hidden_gas")])
@pytest.mark.parametrize("seed", range(4))
def test_observation_ignores_hidden_truth(names, seed):
    cfg = hidden_only(names)
    a = World(cfg, seed, hidden_seed=1000 + seed)
    b = World(cfg, seed, hidden_seed=2000 + seed)

    differs = any(not np.array_equal(x.truth, y.truth) for x, y in zip(a.layers, b.layers))
    assert differs, "숨은 정보가 달라야 시험이 된다"

    builder_a = ObservationBuilder(a.board, cfg)
    builder_b = ObservationBuilder(b.board, cfg)
    gen_a = SpacedCandidates(a.reachable, builder_a.grid, 16, 0.5)
    gen_b = SpacedCandidates(b.reachable, builder_b.grid, 16, 0.5)

    compared = 0
    for tick in range(60):
        obs_a = builder_a.build(a.public_view())
        obs_b = builder_b.build(b.public_view())
        for key in obs_a:
            assert np.array_equal(obs_a[key], obs_b[key]), f"{tick}틱 {key} 관측이 다르다"
        cells_a, mask_a = gen_a.generate(a.public_view())
        cells_b, mask_b = gen_b.generate(b.public_view())
        assert np.array_equal(cells_a, cells_b) and np.array_equal(mask_a, mask_b)
        compared += 1

        if tick % 8 == 0:
            for w, cells, mask in ((a, cells_a, mask_a), (b, cells_b, mask_b)):
                pick = np.flatnonzero(mask)[tick // 8 % int(mask.sum())]
                w.set_subgoal(tuple(int(x) for x in cells[pick]))
        ev_a, ev_b = a.tick(), b.tick()
        # 위험을 발견하거나 맞으면 그때부터 관측이 달라지는 게 정상이다
        if ev_a.discovered or ev_b.discovered or ev_a.damage != ev_b.damage or a.done or b.done:
            break
        if a.pos != b.pos:
            pytest.fail("숨은 것만 다른데 에이전트 위치가 갈라졌다")
    assert compared >= 2


def _goal_cfg(raw):
    """출발지를 먼저 뽑아 숨은 정보가 출발지에 영향을 주지 않는 작은 목표형 판."""
    cfg = load_config("retreat", {"board": {"size": 40}, "max_ticks": 80, "goal": {"min_distance_m": 200.0}, "action": {"reach_m": 120.0}})
    cfg.pop("spawn")
    cfg["hazards"] = raw
    return cfg


def _hidden_kinds():
    base = {r["name"]: r for r in load_config("retreat")["hazards"]}
    gas = next(r for r in load_config("cbrn")["hazards"] if r["name"] == "chemical")
    radiation = next(r for r in load_config("cbrn")["hazards"] if r["name"] == "radiation")
    enemy = {"placement": {"type": "scatter"}, "count_per_km2": 6.0, "spawn_clearance_m": 250.0}
    ambush = {**base["ambush"], **enemy}
    patrol = {**base["patrol"], **enemy}
    far = {"placement": {"type": "scatter"}, "patch_radius_m": 60.0, "spawn_clearance_m": 120.0, "detect_radius_m": 20.0}
    watch = {**base["watch"], **far, "sources_per_km2": 2.0}
    shelling = dict(base["shelling"])
    recon = dict(base["recon_drone"])
    attack = dict(base["attack_drone"])
    plain_gas = {**gas, **far, "sources_per_km2": 3.0}
    plain_radiation = {**radiation, **far, "sources_per_km2": 3.0}
    return {
        "ambush": [ambush],
        "patrol": [patrol],
        "chemical": [plain_gas],
        "radiation": [plain_radiation],
        "watch+shelling": [watch, shelling],
        "drones": [recon, attack],
    }


@pytest.mark.parametrize("kind", sorted(_hidden_kinds()))
@pytest.mark.parametrize("seed", range(4))
def test_every_hidden_hazard_stays_out_of_the_observation(kind, seed):
    """숨은 위협의 위치만 다른 두 판은 무언가 발견하기 전까지 관측이 같아야 한다."""
    cfg = _goal_cfg(_hidden_kinds()[kind])
    a = World(cfg, seed, hidden_seed=3000 + seed)
    b = World(cfg, seed, hidden_seed=4000 + seed)
    assert a.pos == b.pos and a.goal == b.goal
    builder = ObservationBuilder(a.board, cfg)
    compared = 0
    for tick in range(40):
        obs_a, obs_b = builder.build(a.public_view()), builder.build(b.public_view())
        for key in obs_a:
            assert np.array_equal(obs_a[key], obs_b[key]), f"{tick}틱 {key} 관측이 다르다"
        compared += 1
        if a.done or b.done:
            break
        if tick % 8 == 0:
            a.set_subgoal(a.goal)
            b.set_subgoal(b.goal)
        ev_a, ev_b = a.tick(), b.tick()
        heard = any(
            getattr(l, "belief", None) is not None and hasattr(l.belief, "tracks") and l.belief.prob.max() > 0.0
            for l in (*a.layers, *b.layers)
        )
        if ev_a.discovered or ev_b.discovered or ev_a.damage != ev_b.damage or a.done or b.done or heard:
            break
        assert a.pos == b.pos
    assert compared >= 1


def test_measured_gas_is_real_information_not_a_leak():
    """가까이서 측정한 칸은 관측에 들어가야 한다. 멀리 있는 칸은 들어가면 안 된다."""
    cfg = hidden_only(("hidden_gas",))
    cfg["hazards"][0]["measure_noise"] = 0.0
    w = World(cfg, 1)
    layer = w.layers[0]
    layer.truth[:] = 0.0
    far = tuple(int(x) for x in np.argwhere(~w.view)[0])
    r, c = w.pos
    layer.truth[r, c] = 0.6
    layer.truth[far] = 0.9
    w._sense()
    assert w.public_view().field_estimate[r, c] == pytest.approx(0.6)
    assert w.public_view().field_estimate[far] == 0.0


@pytest.mark.parametrize("seed", range(6))
def test_mines_off_the_map_do_not_change_the_observation(seed):
    """사전 지도는 공개 정보다. 지도가 같으면 실제 지뢰가 달라도 관측이 같아야 한다."""
    cfg = load_config("debug_minefield", {"zone": {"wait_ticks": 40}, "max_ticks": 50})
    a, b = World(cfg, seed), World(cfg, seed)
    layer = b.layers[0]
    assert np.array_equal(a.layers[0].prior, layer.prior)
    # 지도에 없는 지뢰를 다른 칸으로 옮긴다
    hidden = layer.truth & (layer.prior == 0.0)
    layer.truth[hidden] = False
    free = np.argwhere(b.board.passable & ~layer.truth & (layer.prior == 0.0))
    far = free[np.hypot(*(free - np.array(b.pos)).T) > 3.0]
    layer.truth[tuple(far[seed % len(far)])] = True
    assert not np.array_equal(a.layers[0].truth, layer.truth)

    builder_a = ObservationBuilder(a.board, cfg)
    builder_b = ObservationBuilder(b.board, cfg)
    for tick in range(30):
        obs_a = builder_a.build(a.public_view())
        obs_b = builder_b.build(b.public_view())
        for key in obs_a:
            assert np.array_equal(obs_a[key], obs_b[key]), f"{tick}틱 {key} 관측이 다르다"
        ev_a, ev_b = a.tick(), b.tick()
        if ev_a.discovered or ev_b.discovered or a.done or b.done:
            break
