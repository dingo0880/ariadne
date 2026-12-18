"""성공 보상 실험 G5·G10 (11/29, CLAUDE.md 9장): 설정은 보상 하나만 B와 다르고, 목표 도달 보상이 그 값으로 들어간다."""

import numpy as np
import pytest

from ariadne_nav.env.ariadne_env import AriadneEnv
from ariadne_nav.rl.settings import load_rl_config


@pytest.mark.parametrize("r", [5, 10])
def test_config_differs_from_b_only_in_goal_reward(r):
    cfg = load_rl_config(f"ppo_split_goal{r}")
    assert cfg["overrides"]["reward"] == {"goal_reached": float(r)}
    base = load_rl_config("ppo_split")
    rest = {k: v for k, v in cfg["overrides"].items() if k != "reward"}
    assert rest == base["overrides"] and cfg["ppo"] == base["ppo"] and cfg["network"] == base["network"]
    assert cfg["run"]["envs"] == base["run"]["envs"]


@pytest.mark.parametrize("seed", [0, 41])  # 0은 목표만 골라 도착하는 판, 41은 죽는 판
def test_goal_reward_is_paid_on_arrival(seed):
    """같은 판·같은 행동에서 목표 도달 보상만 다르면, 도착한 판단의 보상 차이가 그 차이와 같다."""
    rl = {"obs": {"candidate_features": True, "candidate_path_risk": True, "path_risk_scale": 1.0}}
    out = {}
    for r in (1.0, 10.0):
        env = AriadneEnv("cqb", {**rl, "reward": {"goal_reached": r}})
        _, info = env.reset(seed=seed)
        rewards, done = [], False
        while not done:
            _, rew, done, _, info = env.step(0)  # 첫 후보는 늘 목표
            rewards.append(rew)
        out[r] = (rewards, info["outcome"])
    assert len(out[1.0][0]) == len(out[10.0][0]) and out[1.0][1] == out[10.0][1]
    diff = np.array(out[10.0][0]) - np.array(out[1.0][0])
    if out[1.0][1] == "SUCCESS":
        assert np.isclose(diff[-1], 9.0) and np.allclose(diff[:-1], 0.0)
    else:
        assert np.allclose(diff, 0.0)
