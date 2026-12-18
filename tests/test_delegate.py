"""맡기기 행동 (넘기기 학습 M, 11/29 CLAUDE.md 9장)."""

import numpy as np
import pytest
import torch

from ariadne_nav.env.ariadne_env import AriadneEnv
from ariadne_nav.eval.runner import make_agent
from ariadne_nav.rl.settings import load_rl_config

RULES = ["greedy", "chain_d1", "escape_v4"]


def _env(delegate):
    cfg = load_rl_config("ppo_split")
    ov = {**cfg["overrides"], "action": {"delegate": delegate}}
    return AriadneEnv("retreat", ov)


def test_action_space_and_mask():
    plain, env = _env([]), _env(RULES)
    k = plain.num_candidates
    assert plain.action_space.n == k and env.action_space.n == k + 3
    _, info = env.reset(seed=5)
    mask = env.action_masks()
    assert mask.shape == (k + 3,) and mask[k:].all() and np.array_equal(mask[:k], info["action_mask"])
    assert np.array_equal(info["policy_mask"], mask) and info["action_mask"].shape == (k,)


@pytest.mark.parametrize("rule", RULES)
def test_delegate_matches_rule(rule):
    """맡기기 행동은 그 규칙이 같은 관측에서 고른 후보를 실행한 것과 같다."""
    a, b = _env(RULES), _env(RULES)
    obs, info = a.reset(seed=7)
    b.reset(seed=7)
    for _ in range(3):
        choice = make_agent(rule, a.cfg, 0).act(obs, info)
        obs, _, done_a, _, info = a.step(a.num_candidates + RULES.index(rule))
        _, _, done_b, _, info_b = b.step(choice)
        assert info["delegated"] == rule and info_b["delegated"] == ""
        assert a.world.pos == b.world.pos and a.world.t == b.world.t and done_a == done_b
        if done_a:
            break


def test_head_starts_at_zero_and_old_models_load():
    from sb3_contrib import MaskablePPO

    from ariadne_nav.rl.policy import CandidatePolicy

    env = _env(RULES)
    cfg = load_rl_config("ppo_split")
    model = MaskablePPO(CandidatePolicy, env, policy_kwargs={"network": cfg["network"]}, n_steps=8, batch_size=8, device="cpu")
    head = model.policy.action_net
    assert head.delegate is not None and not torch.any(head.delegate.weight) and not torch.any(head.delegate.bias)
    plain = MaskablePPO(CandidatePolicy, _env([]), policy_kwargs={"network": cfg["network"]}, n_steps=8, batch_size=8, device="cpu")
    assert plain.policy.action_net.delegate is None
    assert not any(k.startswith("action_net.delegate") for k in plain.policy.state_dict())
