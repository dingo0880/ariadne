import numpy as np
import pytest

from ariadne_nav.config import load_config
from ariadne_nav.core.world import PublicView, World
from ariadne_nav.env.candidates import SpacedCandidates
from ariadne_nav.env.observation import COST_CHANNEL, NUM_CHANNELS, ObservationBuilder, ReducedGrid


def world_of(size, seed=1, hazards=True):
    over = {"board": {"size": size}}
    if not hazards:
        over["hazards"] = []
    return World(load_config("step1_demo", over), seed)


@pytest.mark.parametrize("size", [20, 64, 100, 256, 1024])
def test_observation_size_is_fixed(size):
    w = world_of(size, hazards=False)
    obs = ObservationBuilder(w.board, w.cfg).build(w.public_view())
    assert obs["global"].shape == (NUM_CHANNELS, 64, 64)
    assert obs["local"].shape == (NUM_CHANNELS, 32, 32)
    assert obs["vector"].shape == (8,)
    for value in obs.values():
        assert value.dtype == np.float32
        assert np.isfinite(value).all()
        assert value.min() >= 0.0 and value.max() <= 1.0


def test_single_mine_survives_max_pooling():
    grid = ReducedGrid((256, 256), 64)
    layer = np.zeros((256, 256), dtype=np.float32)
    layer[201, 37] = 1.0
    pooled = grid.pool(layer, mean=False, pad=0.0)
    assert pooled[201 // 4, 37 // 4] == 1.0
    assert pooled.sum() == 1.0


def test_small_board_is_padded_not_stretched():
    grid = ReducedGrid((20, 20), 64)
    assert grid.block == 1
    layer = np.ones((20, 20), dtype=np.float32) * 0.5
    pooled = grid.pool(layer, mean=True, pad=1.0)
    assert (pooled[:20, :20] == 0.5).all()
    assert (pooled[20:, :] == 1.0).all() and (pooled[:, 20:] == 1.0).all()


def test_board_not_divisible_by_64_is_padded_then_pooled():
    grid = ReducedGrid((100, 100), 64)
    assert grid.block == 2
    layer = np.ones((100, 100), dtype=np.float32)
    pooled = grid.pool(layer, mean=False, pad=0.0)
    assert (pooled[:50, :50] == 1.0).all() and pooled[50:, :].sum() == 0.0


def test_padding_values_follow_the_rule():
    w = world_of(20, hazards=False)
    obs = ObservationBuilder(w.board, w.cfg).build(w.public_view())
    for ch in range(NUM_CHANNELS):
        expected = 1.0 if ch == COST_CHANNEL else 0.0
        assert (obs["global"][ch, 20:, :] == expected).all()
        assert (obs["global"][ch, :, 20:] == expected).all()


def test_local_window_is_centred_and_padded_outside_board():
    w = world_of(64, hazards=False)
    b = ObservationBuilder(w.board, w.cfg)
    w.pos = (0, 0)
    v = w.public_view()
    obs = b.build(v)
    assert (obs["local"][COST_CHANNEL, :16, :] == 1.0).all()
    assert (obs["local"][COST_CHANNEL, :, :16] == 1.0).all()
    w.visited[:] = False
    w.visited[0, 0] = True
    assert b.build(w.public_view())["local"][10, 16, 16] == 1.0


def test_goal_channel_is_empty_in_survival_mode():
    w = world_of(64, hazards=False)
    assert ObservationBuilder(w.board, w.cfg).build(w.public_view())["global"][11].sum() == 0.0


def test_aggregate_channels_can_be_turned_off():
    cfg = load_config("step1_demo", {"obs": {"include_aggregate_risk": False}})
    cfg["hazards"] = [{
        "name": "watch", "visibility": "VISIBLE", "shape": "FIELD", "dynamics": "STATIC",
        "damage": "MODIFIER", "severity": 3, "sources_per_km2": 20.0,
    }]
    w = World(cfg, 4)
    w.layers[0].belief.estimate[:] = 0.7
    assert ObservationBuilder(w.board, w.cfg).build(w.public_view())["global"][13].sum() == 0.0
    on = load_config("step1_demo")
    assert ObservationBuilder(w.board, on).build(w.public_view())["global"][13].max() == pytest.approx(0.7)


def test_public_view_has_no_hazard_names_or_truth():
    names = set(PublicView.__dataclass_fields__)
    assert not {n for n in names if "scenario" in n or "truth" in n or "hazard" in n}


def test_candidates_are_reachable_and_fixed_length():
    for size in (20, 64, 256):
        w = world_of(size)
        grid = ObservationBuilder(w.board, w.cfg).grid
        gen = SpacedCandidates(w.reachable, grid, 16, 0.5)
        cells, valid = gen.generate(w.public_view())
        assert cells.shape == (16, 2) and valid.shape == (16,)
        assert valid.any()
        assert w.reachable[cells[valid, 0], cells[valid, 1]].all()


def test_candidates_spread_out():
    w = world_of(256, hazards=False)
    grid = ObservationBuilder(w.board, w.cfg).grid
    cells, valid = SpacedCandidates(w.reachable, grid, 16, 0.5).generate(w.public_view())
    pts = cells[valid]
    d = np.hypot(*(pts[:, None] - pts[None, :]).transpose(2, 0, 1))
    np.fill_diagonal(d, np.inf)
    assert d.min() > 8


def test_risky_candidates_are_filtered():
    w = world_of(64, hazards=False)
    gen = SpacedCandidates(w.reachable, ObservationBuilder(w.board, w.cfg).grid, 16, 0.5)
    v = w.public_view()
    cells, valid = gen.generate(v)
    v.point_prob[cells[0, 0], cells[0, 1]] = 0.9
    _, after = gen.generate(v)
    assert valid[0] and not after[0]


def test_when_all_candidates_are_risky_one_is_left():
    w = world_of(64, hazards=False)
    gen = SpacedCandidates(w.reachable, ObservationBuilder(w.board, w.cfg).grid, 16, 0.5)
    v = w.public_view()
    v.point_prob[:] = 0.9
    _, valid = gen.generate(v)
    assert valid.sum() == 1 and gen.filter_fallbacks == 1
