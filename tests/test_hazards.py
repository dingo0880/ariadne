import numpy as np
import pytest

from ariadne_nav.config import load_config
from ariadne_nav.core.world import Outcome, World
from ariadne_nav.hazards.layers import FieldLayer, PointLayer, build_layers
from ariadne_nav.hazards.model import Damage, Dynamics, HazardSpec, Onset, Shape, Visibility
from ariadne_nav.rng import make_streams
from ariadne_nav.sensing.belief import FieldBelief, PointBelief
from tests.conftest import grass, make_board

MINE = {
    "name": "mine", "visibility": "HIDDEN", "shape": "POINT", "dynamics": "STATIC",
    "damage": "INSTANT_DEATH", "onset": "PRESENT", "severity": 5,
}
GAS = {
    "name": "gas", "visibility": "HIDDEN", "shape": "FIELD", "dynamics": "SPREAD",
    "damage": "CUMULATIVE", "onset": "PRESENT", "severity": 3, "damage_per_tick": 2.0,
    "spread": {"rate": 0.4, "decay": 0.0, "wind_bias": 0.8, "source_ticks": 200, "wind_jitter": 0.0},
}


def test_five_axes_cover_every_value_in_the_spec():
    assert {v.name for v in Visibility} == {"VISIBLE", "NEAR", "HIDDEN"}
    assert {v.name for v in Shape} == {"POINT", "FIELD", "GLOBAL"}
    assert {v.name for v in Dynamics} >= {"STATIC", "SPREAD", "MOVE", "SCHEDULED", "REACTIVE"}
    assert {v.name for v in Damage} == {
        "INSTANT_DEATH", "LETHAL_PROB", "CUMULATIVE", "BLOCK", "SLOW", "VISION", "MODIFIER",
    }
    assert {v.name for v in Onset} == {"PRESENT", "TIMED", "RANDOM", "TRIGGERED"}


def test_six_properties_keep_numbers_as_numbers():
    spec = HazardSpec.from_config(
        {**MINE, "range_m": 123.0, "detect_radius_m": 15.0, "detect_prob": 0.3, "profile": "MID"}
    )
    props = spec.properties()
    assert list(props) == ["영향 범위", "고도 차이", "이동 여부", "시간에 따른 변화", "관측 가능성", "예상 피해"]
    assert props["영향 범위"]["range_m"] == 123.0
    assert props["관측 가능성"]["detect_prob"] == 0.3
    assert props["예상 피해"]["severity"] == 5


def test_unbuilt_combination_is_reported_not_ignored():
    cfg = load_config("step1_demo", {"hazards": [{**MINE, "dynamics": "MOVE"}]})
    with pytest.raises(NotImplementedError):
        World(cfg, 1)


def test_point_belief_lowers_probability_when_nothing_found():
    b = PointBelief((3, 3), np.full((3, 3), 0.5))
    new = b.update(np.array([1]), np.array([1]), np.array([False]), 0.5)
    assert new == 0
    assert b.prob[1, 1] == pytest.approx(1 / 3)
    assert b.prob[0, 0] == 0.5


def test_point_belief_confirms_when_found():
    b = PointBelief((3, 3))
    assert b.update(np.array([1]), np.array([2]), np.array([True]), 0.5) == 1
    assert b.confirmed[1, 2] and b.prob[1, 2] == 1.0
    assert b.update(np.array([1]), np.array([2]), np.array([True]), 0.5) == 0


def test_certain_detection_clears_the_cell():
    b = PointBelief((3, 3), np.full((3, 3), 0.5))
    b.update(np.array([1]), np.array([1]), np.array([False]), 1.0)
    assert b.prob[1, 1] == 0.0


def test_field_belief_updates_only_measured_cells():
    b = FieldBelief((3, 3))
    b.update(np.array([0]), np.array([0]), np.array([0.7], dtype=np.float32))
    assert b.estimate[0, 0] == pytest.approx(0.7) and b.estimate[1, 1] == 0.0
    assert b.measured.sum() == 1


def make_gas(cfg, n=41):
    spec = HazardSpec.from_config(GAS)
    return FieldLayer(spec, make_board(cfg, grass(n)), np.array([[n // 2, n // 2]]), np.random.default_rng(5))


def test_gas_spreads_downwind(cfg):
    layer = make_gas(cfg)
    wind = np.array([np.sin(layer.wind_angle), np.cos(layer.wind_angle)])
    for _ in range(30):
        layer.evolve()
    yy, xx = np.nonzero(layer.truth)
    weight = layer.truth[yy, xx]
    centre = np.array([(yy * weight).sum(), (xx * weight).sum()]) / weight.sum()
    drift = centre - 20.0
    assert drift @ wind > 0.5


def test_gas_stays_in_range_and_is_stopped_by_walls(cfg):
    from ariadne_nav.core.board import Terrain

    t = grass(21)
    t[:, 14] = int(Terrain.WALL)
    spec = HazardSpec.from_config({**GAS, "spread": {**GAS["spread"], "wind_bias": 0.0}})
    layer = FieldLayer(spec, make_board(cfg, t), np.array([[10, 10]]), np.random.default_rng(0))
    for _ in range(60):
        layer.evolve()
    assert layer.truth.min() >= 0.0 and layer.truth.max() <= 1.0
    assert layer.truth[:, 14].max() == 0.0
    assert layer.truth[:, 15:].max() == 0.0


def test_very_thin_gas_counts_as_nothing(cfg):
    layer = make_gas(cfg)
    for _ in range(5):
        layer.evolve()
    present = layer.truth[layer.truth > 0]
    assert present.min() >= layer.cutoff


def test_gas_evolution_depends_only_on_seed(cfg):
    a, b = make_gas(cfg), make_gas(cfg)
    for _ in range(20):
        a.evolve()
        b.evolve()
    assert np.array_equal(a.truth, b.truth)


def test_sensing_draws_do_not_depend_on_hidden_truth(cfg):
    """난수 소비량으로 숨은 정보가 새지 않아야 한다."""
    board = make_board(cfg, grass(20))
    spec = HazardSpec.from_config({**MINE, "detect_prob": 0.3})
    with_mine = PointLayer(spec, board, np.array([[5, 5]]))
    without = PointLayer(spec, board, np.zeros((0, 2), dtype=np.int64))
    rng_a, rng_b = np.random.default_rng(1), np.random.default_rng(1)
    rr, cc = np.array([5, 5, 6]), np.array([5, 6, 6])
    with_mine.sense(rr, cc, rng_a)
    without.sense(rr, cc, rng_b)
    assert rng_a.random() == rng_b.random()


def test_each_hazard_has_its_own_stream(cfg):
    """위험 하나를 빼도 다른 위험의 배치는 그대로여야 한다."""
    board = make_board(cfg, grass(40))
    both = {"hazards": [dict(MINE, count_per_km2=100.0), dict(GAS, sources_per_km2=10.0)]}
    first = build_layers(both, board, (0, 0), make_streams(9))
    only = build_layers({"hazards": both["hazards"][:1]}, board, (0, 0), make_streams(9))
    assert np.array_equal(first[0].truth, only[0].truth)


def test_first_gas_reading_counts_as_discovery_but_spreading_does_not(cfg):
    layer = make_gas(cfg)
    rr, cc = np.array([20, 20]), np.array([20, 21])
    rng = np.random.default_rng(0)
    assert layer.sense(rr, cc, rng) == 1
    assert layer.sense(rr, cc, rng) == 0
    layer.truth[20, 21] = 0.9
    assert layer.sense(rr, cc, rng) == 0
