"""기억이 있는 정책 L (LSTM, 11/29)."""

import numpy as np
import torch

from ariadne_nav.env.ariadne_env import AriadneEnv
from ariadne_nav.rl.settings import load_rl_config


def _env(config: str) -> AriadneEnv:
    return AriadneEnv("retreat", load_rl_config(config)["overrides"])


def _lstm_model(env, **kw):
    from sb3_contrib import RecurrentPPO

    from ariadne_nav.rl.recurrent import RecurrentCandidatePolicy

    cfg = load_rl_config("ppo_split_lstm")
    return RecurrentPPO(RecurrentCandidatePolicy, env, policy_kwargs={"network": cfg["network"]}, n_steps=8, batch_size=8,
                        n_epochs=1, device="cpu", seed=0, **kw)


def test_mask_in_obs_and_first_decision():
    plain, env = _env("ppo_split"), _env("ppo_split_lstm")
    assert "mask" not in plain.observation_space.spaces
    obs, info = env.reset(seed=3)
    assert env.observation_space.contains(obs)
    assert np.array_equal(obs["mask"] > 0.5, env.action_masks()) and info["first_decision"] is True
    obs, _, _, _, info = env.step(int(np.flatnonzero(info["action_mask"])[0]))
    assert "first_decision" not in info and np.array_equal(obs["mask"] > 0.5, env.action_masks())
    # 마스크를 켜도 다른 관측은 그대로다
    a, _ = plain.reset(seed=3)
    b, _ = env.reset(seed=3)
    assert set(b) - set(a) == {"mask"} and all(np.array_equal(a[k], b[k]) for k in a)


def test_initial_policy_matches_b(tmp_path):
    """B의 학습 전 모델을 복사하면 LSTM 기억과 상관없이 행동 확률과 가치가 B와 같다."""
    from sb3_contrib import MaskablePPO

    from ariadne_nav.rl.policy import CandidatePolicy
    from ariadne_nav.rl.probe import copy_initial

    source = MaskablePPO(CandidatePolicy, _env("ppo_path_risk"), policy_kwargs={"network": load_rl_config("ppo_path_risk")["network"]},
                         n_steps=8, batch_size=8, device="cpu", seed=1)
    source.save(str(tmp_path / "init"))
    b = MaskablePPO(CandidatePolicy, _env("ppo_split"), policy_kwargs={"network": load_rl_config("ppo_split")["network"]},
                    n_steps=8, batch_size=8, device="cpu", seed=2)
    copy_initial(b.policy, tmp_path / "init.zip")
    env = _env("ppo_split_lstm")
    lstm = _lstm_model(env)
    info = copy_initial(lstm.policy, tmp_path / "init.zip", pad_new_inputs=True)
    assert {p["name"].split(".")[0] for p in info["padded"]} == {"lstm_actor", "lstm_critic", "memory_pi", "memory_vf"}

    obs, inf = env.reset(seed=4)
    shape = lstm.policy.lstm_hidden_state_shape
    states = (torch.zeros(shape), torch.zeros(shape))
    for step in range(4):
        mask = env.action_masks()
        t_lstm, _ = lstm.policy.obs_to_tensor(obs)
        t_b, _ = b.policy.obs_to_tensor({k: v for k, v in obs.items() if k != "mask"})
        with torch.no_grad():
            p_b = b.policy.get_distribution(t_b, action_masks=mask).distribution.probs
            start = torch.tensor([1.0 if step == 0 else 0.0])
            dist, new_states = lstm.policy.get_distribution(t_lstm, states, start)
            v_b = b.policy.predict_values(t_b)
            v_l = lstm.policy.predict_values(t_lstm, states, start)
        assert torch.allclose(p_b, dist.distribution.probs, atol=1e-6)
        assert torch.allclose(v_b, v_l, atol=1e-5)
        assert float(dist.distribution.probs[0, ~torch.as_tensor(mask)].sum()) < 1e-6
        if step > 0:
            assert not torch.allclose(new_states[0], states[0])  # 기억은 움직이지만 출력에는 아직 안 들어간다
        states = new_states
        obs, _, done, _, inf = env.step(int(np.flatnonzero(inf["action_mask"])[0]))
        if done:
            break


def test_learn_save_and_play(tmp_path):
    """짧게 학습하고 저장한 뒤 평가용 에이전트로 한 판을 끝까지 둔다. 막힌 행동은 고르지 않는다."""
    from ariadne_nav.eval.runner import play
    from ariadne_nav.rl.agent import PPOAgent
    from ariadne_nav.rl.recurrent import is_recurrent

    env = _env("ppo_split_lstm")
    model = _lstm_model(env)
    model.learn(total_timesteps=16)
    model.save(str(tmp_path / "lstm"))
    assert is_recurrent(tmp_path / "lstm.zip")
    agent = PPOAgent(tmp_path / "lstm.zip")
    assert agent.recurrent

    class Check:
        def __init__(self):
            self.n = 0

        def act(self, obs, info):
            a = agent.act(obs, info)
            assert info["action_mask"][a]
            self.n += 1
            return a

    check = Check()
    episode, _, _ = play("retreat", "ppo", 5, load_rl_config("ppo_split_lstm")["overrides"], agent=check)
    assert check.n == episode.decisions and episode.outcome.name != "RUNNING"
    # 같은 에이전트로 다음 판을 열면 기억이 비워진다 (같은 판을 두 번 두면 결과가 같다)
    again, _, _ = play("retreat", "ppo", 5, load_rl_config("ppo_split_lstm")["overrides"], agent=check)
    assert (again.outcome, again.ticks) == (episode.outcome, episode.ticks)
