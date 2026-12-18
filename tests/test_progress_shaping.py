"""진행 보상 (reward.progress_shaping, 11/29, CLAUDE.md 9장)."""

import numpy as np
import pytest

from ariadne_nav.env.ariadne_env import AriadneEnv
from ariadne_nav.rl.settings import load_rl_config

RL = {"obs": {"candidate_features": True, "candidate_path_risk": True, "path_risk_scale": 1.0}}


def _run(overrides, seed, pick=0):
    """같은 판에서 고를 수 있는 후보 중 pick번째를 계속 고른다. (보상, 진행 보상) 목록."""
    env = AriadneEnv("cqb", overrides)
    _, info = env.reset(seed=seed)
    rewards, terms, done = [], [], False
    while not done:
        allowed = np.flatnonzero(info["action_mask"])
        _, r, done, _, info = env.step(int(allowed[min(pick, allowed.size - 1)]))
        rewards.append(r)
        terms.append(info.get("shaping", 0.0))
    return env, rewards, terms


def test_off_by_default_keeps_rewards():
    _, plain, terms = _run(RL, 41)
    _, zero, _ = _run({**RL, "reward": {"progress_shaping": 0.0}}, 41)
    assert plain == zero and all(t == 0.0 for t in terms)


@pytest.mark.parametrize("seed,pick", [(41, 0), (41, 3), (7, 1)])
def test_episode_total_is_constant_with_unit_gamma(seed, pick):
    """γ = 1이면 진행 보상의 한 판 합은 −Φ(출발) = c로 늘 같다 (끝난 상태 Φ = 0). 다른 보상은 그대로다."""
    shaped = {**RL, "reward": {"progress_shaping": 1.0, "shaping_gamma": 1.0}}
    _, plain, _ = _run(RL, seed, pick)
    env, rewards, terms = _run(shaped, seed, pick)
    assert len(rewards) == len(plain)
    assert np.allclose(np.array(rewards) - np.array(plain), terms)
    assert np.isclose(sum(terms), 1.0)


def test_potential_is_progress_fraction():
    env = AriadneEnv("cqb", {**RL, "reward": {"progress_shaping": 1.0}})
    env.reset(seed=41)
    assert np.isclose(env._phi, -1.0)  # 출발 칸은 비율 1
    goal = env.world.goal
    env.world.pos = goal
    assert np.isclose(env._potential(), 0.0)


def test_rl_config_turns_it_on():
    cfg = load_rl_config("ppo_split_shaping")
    assert cfg["overrides"]["reward"] == {"progress_shaping": 1.0, "shaping_gamma": 0.999}
    base = load_rl_config("ppo_split")
    rest = {k: v for k, v in cfg["overrides"].items() if k != "reward"}
    assert rest == base["overrides"] and cfg["ppo"] == base["ppo"] and cfg["network"] == base["network"]
