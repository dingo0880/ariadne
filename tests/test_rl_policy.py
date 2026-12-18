"""PPO 정책 신경망. torch와 sb3-contrib가 있는 PC에서만 돈다."""

from functools import partial

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("sb3_contrib")

from sb3_contrib import MaskablePPO  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv  # noqa: E402

from ariadne_nav.config import load_config  # noqa: E402
from ariadne_nav.core.world import World  # noqa: E402
from ariadne_nav.env.ariadne_env import AriadneEnv  # noqa: E402
from ariadne_nav.rl.agent import PPOAgent  # noqa: E402
from ariadne_nav.rl.board_cache import Verdict  # noqa: E402
from ariadne_nav.rl.mixed_env import MixedScenarioEnv  # noqa: E402
from ariadne_nav.rl.policy import AriadneExtractor, CandidateHead, CandidatePolicy, gather_at  # noqa: E402

RL = {"obs": {"candidate_features": True}}
SMALL = {"context_dim": 32, "candidate_dim": 16, "value_hidden": 32}


def _batch(obs_list):
    return {k: torch.as_tensor(np.stack([o[k] for o in obs_list])) for k in obs_list[0]}


def _observations(n=3):
    env = AriadneEnv("cqb", RL)
    out = []
    for seed in range(n):
        obs, _ = env.reset(seed=seed)
        out.append(obs)
    return env, out


def test_gather_reads_the_candidate_cell():
    fmap = torch.arange(2 * 3 * 4 * 4, dtype=torch.float32).reshape(2, 3, 4, 4)
    pos = torch.tensor([[[0.6, 0.1], [0.99, 0.99]], [[0.0, 0.0], [0.3, 0.8]]])
    got = gather_at(fmap, pos)
    assert got.shape == (2, 2, 3)
    assert torch.equal(got[0, 0], fmap[0, :, 2, 0])
    assert torch.equal(got[0, 1], fmap[0, :, 3, 3])
    assert torch.equal(got[1, 1], fmap[1, :, 1, 3])


def test_scores_follow_the_candidates_not_their_numbers():
    """후보 순서를 바꾸면 점수도 똑같이 바뀐다."""
    env, obs_list = _observations(2)
    torch.manual_seed(0)
    fx = AriadneExtractor(env.observation_space, 32, 16)
    head = CandidateHead(32, env.num_candidates, 16)
    batch = _batch(obs_list)
    perm = torch.randperm(env.num_candidates)
    shuffled = dict(batch, cand=batch["cand"][:, perm], cand_pos=batch["cand_pos"][:, perm])
    with torch.no_grad():
        a = head(fx(batch))
        b = head(fx(shuffled))
    assert a.shape == (2, env.num_candidates)
    assert torch.allclose(a[:, perm], b, atol=1e-5)


def _mixed():
    seeds = {"cqb": [41, 42]}
    cfg = load_config("cqb")
    verdicts = {"cqb": {s: Verdict(World(cfg, s).rerolls, World(cfg, s).pos) for s in seeds["cqb"]}}
    return MixedScenarioEnv(["cqb"], seeds, RL, verdicts)


def test_short_training_runs_and_respects_the_mask(tmp_path):
    vec = DummyVecEnv([_mixed, _mixed])
    model = MaskablePPO(
        CandidatePolicy, vec, policy_kwargs={"network": SMALL}, n_steps=16, batch_size=16, n_epochs=1, seed=0, device="cpu"
    )
    # 점수기가 최적화 대상에 들어 있어야 학습된다
    head_params = {id(p) for p in model.policy.action_net.parameters()}
    optimised = {id(p) for group in model.policy.optimizer.param_groups for p in group["params"]}
    assert head_params <= optimised
    model.learn(total_timesteps=64)
    model.save(tmp_path / "tiny")

    agent = PPOAgent(tmp_path / "tiny.zip")
    env = AriadneEnv("cqb", RL)
    obs, info = env.reset(seed=43)
    for _ in range(5):
        action = agent.act(obs, info)
        assert info["action_mask"][action]
        obs, _, done, _, info = env.step(action)
        if done:
            break


def test_spawned_workers_train_and_the_evaluation_code_runs(tmp_path):
    """실제 사용 경로: Windows처럼 spawn으로 학습 프로세스를 띄우고, 저장본을 step5의 평가 코드로 돈다."""
    from stable_baselines3.common.vec_env import SubprocVecEnv

    from ariadne_nav.eval import step5

    seeds = {"cqb": [41, 42]}
    cfg = load_config("cqb")
    verdicts = {"cqb": {s: Verdict(World(cfg, s).rerolls, World(cfg, s).pos) for s in seeds["cqb"]}}
    make = partial(MixedScenarioEnv, ["cqb"], seeds, RL, verdicts)
    vec = SubprocVecEnv([make, make], start_method="spawn")
    try:
        model = MaskablePPO(
            CandidatePolicy, vec, policy_kwargs={"network": SMALL}, n_steps=16, batch_size=16, n_epochs=1,
            seed=0, device="cpu",
        )
        model.learn(total_timesteps=64)
        model.save(tmp_path / "tiny")
    finally:
        vec.close()

    tasks = [("cqb", 43, RL, True, None, frozenset()), ("cqb", 44, RL, False, None, frozenset())]
    results = step5.run_model(tmp_path / "tiny.zip", tasks, workers=1)
    assert [(name, e.seed) for name, e, _ in results] == [("cqb", 43), ("cqb", 44)]
    assert all(e.decisions > 0 for _, e, _ in results)
