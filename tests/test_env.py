import numpy as np
import pytest

gym = pytest.importorskip("gymnasium")

from ariadne_nav.agents.random_agent import RandomAgent
from ariadne_nav.env.ariadne_env import AriadneEnv


def play(env, seed, limit=200):
    obs, info = env.reset(seed=seed)
    agent = RandomAgent(np.random.default_rng(seed))
    done = False
    total = 0.0
    steps = 0
    while not done and steps < limit:
        obs, reward, done, truncated, info = env.step(agent.act(obs, info))
        assert not truncated
        total += reward
        steps += 1
    return obs, info, total


def test_environment_is_registered():
    assert gym.make("Ariadne-Step1Demo-v0") is not None
    assert gym.make("Ariadne-DebugMinefield-v0") is not None


def test_reset_and_step_shapes():
    env = AriadneEnv()
    obs, info = env.reset(seed=1)
    assert env.observation_space.contains(obs)
    assert info["action_mask"].shape == (16,)
    obs, reward, done, truncated, info = env.step(int(np.flatnonzero(info["action_mask"])[0]))
    assert env.observation_space.contains(obs)
    assert isinstance(reward, float)


def test_episode_reaches_an_end():
    for seed in range(5):
        env = AriadneEnv()
        _, info, _ = play(env, seed, limit=2000)
        assert info["outcome"] != "RUNNING"


def test_same_seed_same_episode():
    a, b = AriadneEnv(), AriadneEnv()
    obs_a, info_a, total_a = play(a, 5)
    obs_b, info_b, total_b = play(b, 5)
    assert total_a == total_b
    assert np.array_equal(obs_a["global"], obs_b["global"])
    assert info_a["outcome"] == info_b["outcome"]


def test_reward_for_death_and_stages():
    env = AriadneEnv(overrides={"hazards": [], "board": {"size": 32}, "zone": {"wait_ticks": 2, "shrink_ticks": 2}})
    obs, info = env.reset(seed=1)
    final = env.world.zone.current_mask(env.world.zone.end_tick)
    env.world.pos = tuple(int(x) for x in np.argwhere(final)[0])
    total = 0.0
    done = False
    while not done:
        obs, reward, done, _, info = env.step(int(np.flatnonzero(info["action_mask"])[0]))
        total += reward
    assert info["outcome"] in ("SUCCESS", "ENDED_OUTSIDE", "DEAD_ZONE")
    assert total >= 1.0 or info["outcome"] == "DEAD_ZONE"


def test_scenario_name_is_not_in_observation():
    env = AriadneEnv()
    obs, info = env.reset(seed=1)
    assert set(obs) == {"global", "local", "vector"}
    assert all(not isinstance(v, str) for v in info.values() if v is not info["outcome"])


def test_hidden_seed_option_changes_only_hazards():
    env = AriadneEnv()
    env.reset(seed=1, options={"hidden_seed": 10})
    first = [l.truth.copy() for l in env.world.layers]
    terrain = env.world.board.terrain.copy()
    env.reset(seed=1, options={"hidden_seed": 20})
    assert np.array_equal(terrain, env.world.board.terrain)
    assert any(not np.array_equal(x, y.truth) for x, y in zip(first, env.world.layers))
