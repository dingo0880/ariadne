"""후보마다 경로 위 위험 합·최대 (obs.candidate_path_risk, 11/10)."""

import numpy as np
import pytest

from ariadne_nav.core.moves import MoveGraph
from ariadne_nav.core.pathing import plan_path
from ariadne_nav.env.ariadne_env import AriadneEnv
from ariadne_nav.env.candidate_obs import NUM_CANDIDATE_FEATURES, NUM_PATH_RISK_FEATURES, path_risk_features, path_risk_raw
from tests.test_no_leak import _goal_cfg, _hidden_kinds

RL = {"obs": {"candidate_features": True}}
RLP = {"obs": {"candidate_features": True, "candidate_path_risk": True}}


def test_path_must_cross_the_stripe():
    """위험 띠를 꼭 건너야 하는 후보만 경로 위험이 크다. 갈 수 없는 후보는 합 inf, 최대 1."""
    cost = np.ones((11, 11))
    cost[0, 10] = np.inf
    risk = np.zeros((11, 11))
    risk[:, 5] = 0.4  # 판을 세로로 가로지르는 띠
    graph = MoveGraph(cost)
    cells = np.array([[5, 2], [5, 10], [5, 0], [0, 10]])
    sums, maxs = path_risk_raw(graph, cost, risk, 20.0, (5, 0), cells)
    assert sums[0] == 0.0 and maxs[0] == 0.0
    assert np.isclose(sums[1], 0.4) and np.isclose(maxs[1], 0.4)  # 띠를 한 칸만 지난다
    assert sums[2] == 0.0 and maxs[2] == 0.0  # 제자리
    assert np.isinf(sums[3]) and maxs[3] == 1.0
    feats = path_risk_features(sums, maxs, 1.0)
    assert np.isclose(feats[1, 0], 1 - np.exp(-0.4)) and feats[3, 0] == 1.0 and feats[3, 1] == 1.0


@pytest.mark.parametrize("scenario,seed", [("retreat", 2), ("radiation", 1), ("cqb", 5)])
def test_path_is_the_path_the_world_will_walk(scenario, seed):
    """되짚은 길이 World.set_subgoal의 plan_path와 같아서 합·최대가 그 길의 값과 같다."""
    env = AriadneEnv(scenario, RLP)
    obs, info = env.reset(seed=seed)
    for _ in range(3):
        w = env.world
        view = w.public_view()
        risk = view.risk_map()
        sums, maxs = env.candidate_path_risk_raw(view)
        for i, cell in enumerate(info["candidates"]):
            target = (int(cell[0]), int(cell[1]))
            path = plan_path(w.known_cost, w.pos, target, risk, w.risk_weight, w.graph)
            if target == w.pos:
                assert sums[i] == 0.0
            elif not path:
                assert np.isinf(sums[i]) and maxs[i] == 1.0
            else:
                values = np.array([risk[c] for c in path], dtype=np.float64)
                assert np.isclose(sums[i], values.sum()) and np.isclose(maxs[i], values.max())
        assert obs["cand"].shape == (env.num_candidates, NUM_CANDIDATE_FEATURES + NUM_PATH_RISK_FEATURES)
        assert env.observation_space.contains(obs)
        obs, _, done, _, info = env.step(int(np.flatnonzero(info["action_mask"])[-1]))
        if done:
            break


def test_off_keeps_the_old_observation():
    plain = AriadneEnv("cqb", RL)
    obs_plain, _ = plain.reset(seed=4)
    more = AriadneEnv("cqb", RLP)
    obs_more, _ = more.reset(seed=4)
    assert obs_plain["cand"].shape == (plain.num_candidates, NUM_CANDIDATE_FEATURES)
    assert np.array_equal(obs_plain["cand"], obs_more["cand"][:, :NUM_CANDIDATE_FEATURES])
    for key in ("global", "local", "vector", "self", "cand_pos"):
        assert np.array_equal(obs_plain[key], obs_more[key])


@pytest.mark.parametrize("kind", ["ambush", "chemical", "drones"])
@pytest.mark.parametrize("seed", range(2))
def test_path_risk_ignores_hidden_truth(kind, seed):
    """숨은 위협의 위치만 다른 두 판은 무언가 발견하기 전까지 경로 위험 특징도 같아야 한다."""
    cfg = _goal_cfg(_hidden_kinds()[kind])
    cfg["obs"]["candidate_features"] = True
    cfg["obs"]["candidate_path_risk"] = True
    envs = []
    for hidden in (3000 + seed, 4000 + seed):
        env = AriadneEnv("retreat", RLP)
        env.cfg = cfg
        env.reset(seed=seed, options={"hidden_seed": hidden})
        envs.append(env)
    a, b = envs
    compared = 0
    for tick in range(40):
        obs_a, _ = a._observe()
        obs_b, _ = b._observe()
        assert np.array_equal(obs_a["cand"], obs_b["cand"]), f"{tick}틱 cand가 다르다"
        compared += 1
        if a.world.done or b.world.done:
            break
        if tick % 8 == 0:
            a.world.set_subgoal(a.world.goal)
            b.world.set_subgoal(b.world.goal)
        ev_a, ev_b = a.world.tick(), b.world.tick()
        heard = any(
            getattr(l, "belief", None) is not None and hasattr(l.belief, "tracks") and l.belief.prob.max() > 0.0
            for l in (*a.world.layers, *b.world.layers)
        )
        if ev_a.discovered or ev_b.discovered or ev_a.damage != ev_b.damage or a.world.done or b.world.done or heard:
            break
    assert compared >= 1
