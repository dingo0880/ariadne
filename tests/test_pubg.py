"""배그 재현 판 목표형 (11/29, CLAUDE.md 7장). 기록(outputs/pubg/)이 없으면 건너뛴다."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from ariadne_nav.agents.oracle import State, play_plan
from ariadne_nav.config import load_config
from ariadne_nav.core.solver import Solver
from ariadne_nav.core.world import Outcome
from ariadne_nav.env.observation import ObservationBuilder
from ariadne_nav.rl.board_cache import engine_hash

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "outputs" / "pubg" / "erangel_256.npz").exists(), reason="배그 기록이 없다")


def _world(seed, cfg=None, hidden_seed=None):
    from ariadne_nav.pubg.world import PubgWorld

    return PubgWorld(cfg or load_config("pubg_goal"), seed, hidden_seed)


def test_engine_hash_is_untouched():
    """배그 코드는 엔진 지문 밖에 있다. 불러와도 학습 판 캐시의 지문이 그대로다."""
    before = engine_hash()
    import ariadne_nav.pubg.world  # noqa: F401

    assert engine_hash() == before == "b1d023aadb0604ed" + before[16:]


@pytest.mark.parametrize("seed", range(4))
def test_oracle_plan_survives_in_the_real_world(seed):
    """신의 표(기록한 킬 위협의 시각·자리·사거리)가 World의 판정과 같아야 신의 계획대로 산다."""
    world = _world(seed)
    solver = Solver(world.board, world.zone, world.layers, world.max_ticks, world.mode, world.goal, world.graph)
    plan = solver.plan(State(0, world.pos, world.hp, 0.0))
    assert plan is not None, "출발지 규칙이 신이 살 수 있는 칸만 고른다"
    fresh = _world(seed)
    play_plan(fresh, plan)
    assert fresh.outcome is Outcome.SUCCESS, fresh.killer


@pytest.mark.parametrize("seed", range(3))
def test_observation_ignores_hidden_kill_records(seed, monkeypatch):
    """킬 기록(숨은 위협)만 다른 두 판의 처음 관측이 같다. 탐지 난수 개수도 숨은 정보와 무관하다."""
    import ariadne_nav.pubg.world as pw

    cfg = load_config("pubg_goal", {"spawn": {"require_solvable": False, "hazard_clearance_m": 0.0}})
    a = _world(seed, cfg)
    real = pw.match_for_seed

    def shifted(c, s):
        m = real(c, s)
        kills = [[t, kx + 9000.0, ky - 7000.0, *rest] for t, kx, ky, *rest in m.kills[: len(m.kills) // 2]]
        return replace(m, kills=kills)

    monkeypatch.setattr(pw, "match_for_seed", shifted)
    b = _world(seed, cfg)
    assert a.pos == b.pos and a.goal == b.goal
    assert not np.array_equal(a.layers[0].all_pos, b.layers[0].all_pos), "숨은 정보가 달라야 시험이 된다"
    obs_a = ObservationBuilder(a.board, cfg).build(a.public_view())
    obs_b = ObservationBuilder(b.board, cfg).build(b.public_view())
    for key in obs_a:
        assert np.array_equal(obs_a[key], obs_b[key]), key
    assert a.streams.sensing.random() == b.streams.sensing.random()


def test_bot_kills_are_weak_threats():
    world = _world(0)
    layer = world.layers[0]
    spec = layer.spec
    assert set(np.round(layer.prob / spec.death_prob, 6)) <= {1.0, round(float(spec.params["bot_scale"]), 6)}
