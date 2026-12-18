"""요소를 더한 v2 판 (11/29). 원래 판에 고지대 감시만 더하고 나머지는 같은지 본다."""

import pytest

from ariadne_nav.config import load_config
from ariadne_nav.core.world import World
from ariadne_nav.hazards.model import HazardSpec
from ariadne_nav.rl.settings import check_seed_ranges, load_rl_config

V2 = ("retreat_v2", "radiation_v2", "cbrn_v2", "urban_v2")


@pytest.mark.parametrize("name", V2)
def test_v2_adds_overwatch_only(name):
    v1, v2 = load_config(name[:-3]), load_config(name)
    extra = [h for h in v2["hazards"] if h["name"] not in {x["name"] for x in v1["hazards"]}]
    assert [h["name"] for h in extra] == ["overwatch"]
    assert v2["hazards"][: len(v1["hazards"])] == v1["hazards"]
    same = lambda cfg: {k: v for k, v in cfg.items() if k not in ("hazards", "scenario")}  # noqa: E731
    assert same(v2) == same(v1)
    ow = HazardSpec.from_config(extra[0])
    assert (ow.visibility.name, ow.shape.name, ow.dynamics.name, ow.damage.name) == ("HIDDEN", "POINT", "STATIC", "LETHAL_PROB")
    assert ow.range_m == 300.0 and "hint" not in ow.params


def test_v2_board_has_elements():
    w = World(load_config("retreat_v2"), 3)
    names = {layer.spec.name: layer for layer in w.layers}
    assert len(names["overwatch"].pos) > 0 and "hazard_band" not in names


def test_v2_split_config():
    cfg = load_rl_config("ppo_split_v2")
    assert cfg["train_scenarios"] == ["retreat_v2", "radiation_v2", "cqb"]
    assert cfg["test_scenarios"] == ["cbrn_v2", "urban_v2", "fire"]
    check_seed_ranges(cfg)
