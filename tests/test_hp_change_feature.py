"""self 맨 뒤의 직전 판단 대비 체력 변화 (obs.self_hp_change, 11/26)."""

import numpy as np

from ariadne_nav.env.ariadne_env import AriadneEnv
from ariadne_nav.env.candidate_obs import NUM_SELF_FEATURES

RL = {"obs": {"candidate_features": True, "candidate_path_risk": True, "path_risk_scale": 1.0}}
HP = {"obs": dict(RL["obs"], self_hp_change=True)}


def test_off_by_default_and_same_other_values():
    off = AriadneEnv("cqb", RL)
    on = AriadneEnv("cqb", HP)
    assert off.observation_space["self"].shape == (NUM_SELF_FEATURES,)
    assert on.observation_space["self"].shape == (NUM_SELF_FEATURES + 1,)
    a, _ = off.reset(seed=41)
    b, _ = on.reset(seed=41)
    # 붙인 값 말고는 관측이 그대로다
    assert np.array_equal(a["self"], b["self"][:-1])
    for key in ("global", "local", "vector", "cand", "cand_pos"):
        assert np.array_equal(a[key], b[key])
    assert b["self"][-1] == 0.0  # 첫 판단은 0
    assert on.observation_space.contains(b)


def test_change_since_last_decision():
    env = AriadneEnv("cqb", HP)
    env.reset(seed=41)
    max_hp = env.world.max_hp
    env.world.hp -= 10.0
    obs, _ = env._observe()
    assert np.isclose(obs["self"][-1], -10.0 / max_hp)
    # 그 뒤 체력이 그대로면 다음 판단의 변화는 0이다 (한동안 같은 체력이었다는 뜻)
    obs, _ = env._observe()
    assert obs["self"][-1] == 0.0
    env.world.hp -= 30.0
    obs, _ = env._observe()
    assert np.isclose(obs["self"][-1], -30.0 / max_hp)


def test_real_steps_match_hp_record():
    env = AriadneEnv("cqb", HP)
    obs, info = env.reset(seed=41)
    before = env.world.hp
    done = False
    while not done:
        obs, _, done, _, info = env.step(int(np.flatnonzero(info["action_mask"])[0]))
        if done:
            break
        assert np.isclose(obs["self"][-1], (env.world.hp - before) / env.world.max_hp)
        before = env.world.hp
