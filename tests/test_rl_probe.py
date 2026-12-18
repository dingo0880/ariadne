"""기록 학습기(rl/probe.py)와 추출기 분리 정책. torch와 sb3-contrib가 있는 PC에서만 돈다."""

import copy
import csv

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("sb3_contrib")

from sb3_contrib import MaskablePPO  # noqa: E402
from stable_baselines3.common.logger import Logger  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv  # noqa: E402

from ariadne_nav.config import load_config  # noqa: E402
from ariadne_nav.core.world import World  # noqa: E402
from ariadne_nav.rl.board_cache import Verdict  # noqa: E402
from ariadne_nav.rl.mixed_env import MixedScenarioEnv  # noqa: E402
from ariadne_nav.rl.policy import CandidatePolicy  # noqa: E402
from ariadne_nav.rl.probe import POLICY_GROUPS, ProbedMaskablePPO, copy_initial, group_of  # noqa: E402

RL = {"obs": {"candidate_features": True, "candidate_path_risk": True, "path_risk_scale": 1.0}}
SMALL = {"context_dim": 32, "candidate_dim": 16, "value_hidden": 32}


RECENT = {"obs": dict(RL["obs"], candidate_recent=True)}


def _mixed(overrides=None):
    seeds = {"cqb": [41, 42]}
    cfg = load_config("cqb")
    verdicts = {"cqb": {s: Verdict(World(cfg, s).rerolls, World(cfg, s).pos) for s in seeds["cqb"]}}
    return MixedScenarioEnv(["cqb"], seeds, overrides or RL, verdicts)


def _model(cls, split: bool, seed: int = 0, overrides=None):
    vec = DummyVecEnv([lambda: _mixed(overrides), lambda: _mixed(overrides)])
    network = dict(SMALL, share_features_extractor=not split)
    model = cls(CandidatePolicy, vec, policy_kwargs={"network": network}, n_steps=16, batch_size=16, n_epochs=2,
                seed=seed, device="cpu")
    model.set_logger(Logger(folder=None, output_formats=[]))
    return model


def _collect(model):
    _, callback = model._setup_learn(model.n_steps * model.n_envs, callback=None, reset_num_timesteps=True, progress_bar=False)
    callback.on_training_start(locals(), globals())
    model.collect_rollouts(model.env, callback, model.rollout_buffer, model.n_steps, use_masking=True)


def _outputs(model):
    buf = model.rollout_buffer
    obs = {k: torch.as_tensor(v.reshape(-1, *v.shape[2:])) for k, v in buf.observations.items()}
    masks = torch.as_tensor(buf.action_masks.reshape(-1, buf.action_masks.shape[-1]))
    with torch.no_grad():
        dist = model.policy.get_distribution(obs, action_masks=masks)
        values = model.policy.predict_values(obs)
    return dist.distribution.probs, values


def test_every_parameter_has_a_group():
    for split in (False, True):
        model = _model(MaskablePPO, split)
        names = [n for n, _ in model.policy.named_parameters()]
        groups = {group_of(n) for n in names}
        assert ("vf.extractor" in groups) is split
        assert {"pi.context", "head.last", "vf.hidden", "vf.out"} <= groups
        # 정책이 쓰는 추출기는 항상 features_extractor라는 이름으로 나온다
        assert model.policy.pi_features_extractor is model.policy.features_extractor


def test_split_copy_starts_from_the_same_policy_and_value(tmp_path):
    shared = _model(MaskablePPO, split=False)
    shared.save(tmp_path / "shared")
    split = _model(MaskablePPO, split=True, seed=123)
    info = copy_initial(split.policy, tmp_path / "shared.zip")
    assert not info["already_equal"]
    assert split.policy.vf_features_extractor is not split.policy.pi_features_extractor
    _collect(shared)
    split.rollout_buffer = copy.deepcopy(shared.rollout_buffer)
    p_a, v_a = _outputs(shared)
    p_b, v_b = _outputs(split)
    assert torch.allclose(p_a, p_b, atol=1e-6)
    assert torch.allclose(v_a, v_b, atol=1e-5)
    # 공유형끼리 복사하면 이미 같다
    again = _model(MaskablePPO, split=False)
    assert copy_initial(again.policy, tmp_path / "shared.zip")["already_equal"]


def test_padded_copy_ignores_the_new_features(tmp_path):
    """후보 특징이 2개 늘어난 분리형(11/24 E)에 공유형을 복사하면, 새 특징 값과 상관없이 원본과 같은 확률·가치다."""
    shared = _model(MaskablePPO, split=False)
    shared.save(tmp_path / "shared")
    wide = _model(MaskablePPO, split=True, seed=7, overrides=RECENT)
    with pytest.raises(ValueError):
        copy_initial(wide.policy, tmp_path / "shared.zip")
    info = copy_initial(wide.policy, tmp_path / "shared.zip", pad_new_inputs=True)
    # 분리형의 state_dict에는 정책 추출기가 features_extractor와 pi_features_extractor 두 이름으로 들어 있다
    assert {p["name"] for p in info["padded"]} == {"features_extractor.candidate.0.weight",
                                                  "pi_features_extractor.candidate.0.weight",
                                                  "vf_features_extractor.candidate.0.weight"}
    _collect(wide)
    buf = wide.rollout_buffer
    obs = {k: torch.as_tensor(v.reshape(-1, *v.shape[2:])) for k, v in buf.observations.items()}
    assert float(obs["cand"][..., -2:].abs().sum()) > 0.0  # 새 특징이 실제로 0이 아닌 값을 가진다
    masks = torch.as_tensor(buf.action_masks.reshape(-1, buf.action_masks.shape[-1]))
    narrow = dict(obs, cand=obs["cand"][..., :-2])
    with torch.no_grad():
        p_w = wide.policy.get_distribution(obs, action_masks=masks).distribution.probs
        v_w = wide.policy.predict_values(obs)
        p_s = shared.policy.get_distribution(narrow, action_masks=masks).distribution.probs
        v_s = shared.policy.predict_values(narrow)
    assert torch.allclose(p_w, p_s, atol=1e-6)
    assert torch.allclose(v_w, v_s, atol=1e-5)


def test_resume_keeps_weights_optimizer_and_counters(tmp_path):
    """이어 학습(train --resume, 11/27): 가중치·옵티마이저 상태·판단 수·갱신 수가 그대로이고 목표 판단 수까지 이어진다."""
    from ariadne_nav.rl.train import load_for_resume, remaining_steps

    model = _model(ProbedMaskablePPO, split=True)
    model.learn(total_timesteps=64)
    model.save(tmp_path / "run")
    vec = DummyVecEnv([lambda: _mixed(), lambda: _mixed()])
    again = load_for_resume(ProbedMaskablePPO, tmp_path / "run.zip", vec, "cpu", 1000)
    assert again.num_timesteps == model.num_timesteps and again._n_updates == model._n_updates > 0
    for (name, a), b in zip(model.policy.state_dict().items(), again.policy.state_dict().values()):
        assert torch.equal(a.cpu(), b.cpu()), name
    sa, sb = model.policy.optimizer.state_dict(), again.policy.optimizer.state_dict()
    assert sa["state"].keys() == sb["state"].keys() and len(sa["state"]) > 0
    for k in sa["state"]:
        for key, value in sa["state"][k].items():
            assert torch.equal(torch.as_tensor(value).cpu(), torch.as_tensor(sb["state"][k][key]).cpu())
    again.set_logger(Logger(folder=None, output_formats=[]))
    target = again.num_timesteps + 64
    again.learn(total_timesteps=remaining_steps(target, again.num_timesteps), reset_num_timesteps=False)
    assert target <= again.num_timesteps < target + 32 and again._n_updates > model._n_updates
    with pytest.raises(SystemExit):
        remaining_steps(10, 10)


HP_CHANGE = {"obs": dict(RL["obs"], self_hp_change=True)}


def test_padded_copy_ignores_hp_change(tmp_path):
    """self 맨 뒤에 체력 변화가 붙은 분리형(11/26 H)에 공유형을 복사하면, 그 값과 상관없이 원본과 같은 확률·가치다."""
    shared = _model(MaskablePPO, split=False)
    shared.save(tmp_path / "shared")
    wide = _model(MaskablePPO, split=True, seed=11, overrides=HP_CHANGE)
    with pytest.raises(ValueError):
        copy_initial(wide.policy, tmp_path / "shared.zip")
    info = copy_initial(wide.policy, tmp_path / "shared.zip", pad_new_inputs=True)
    assert {p["name"] for p in info["padded"]} == {"features_extractor.vector.0.weight",
                                                  "pi_features_extractor.vector.0.weight",
                                                  "vf_features_extractor.vector.0.weight"}
    _collect(wide)
    buf = wide.rollout_buffer
    obs = {k: torch.as_tensor(v.reshape(-1, *v.shape[2:])) for k, v in buf.observations.items()}
    # 새 값을 아무 값으로 바꿔도 출력이 같아야 한다 (새 열의 가중치가 0)
    obs["self"] = obs["self"].clone()
    obs["self"][:, -1] = torch.linspace(-1.0, 0.0, obs["self"].shape[0])
    masks = torch.as_tensor(buf.action_masks.reshape(-1, buf.action_masks.shape[-1]))
    narrow = dict(obs, self=obs["self"][:, :-1])
    with torch.no_grad():
        p_w = wide.policy.get_distribution(obs, action_masks=masks).distribution.probs
        v_w = wide.policy.predict_values(obs)
        p_s = shared.policy.get_distribution(narrow, action_masks=masks).distribution.probs
        v_s = shared.policy.predict_values(narrow)
    assert torch.allclose(p_w, p_s, atol=1e-6)
    assert torch.allclose(v_w, v_s, atol=1e-5)


@pytest.mark.parametrize("split", [False, True])
def test_probed_update_matches_maskable_ppo(tmp_path, split):
    plain = _model(MaskablePPO, split)
    probed = _model(ProbedMaskablePPO, split)
    probed.policy.load_state_dict(plain.policy.state_dict())
    probed.probe_dir = tmp_path
    _collect(plain)
    probed.rollout_buffer = copy.deepcopy(plain.rollout_buffer)
    state = np.random.get_state()  # 미니배치 순서를 같게 한다 (sb3가 전역 numpy 난수를 쓴다)
    plain.train()
    np.random.set_state(state)
    probed.train()
    for (name, a), (_, b) in zip(plain.policy.named_parameters(), probed.policy.named_parameters()):
        assert torch.allclose(a, b, atol=1e-6, rtol=1e-5), name

    with (tmp_path / "probe_steps.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == probed.n_epochs * (probed.n_steps * probed.n_envs // probed.batch_size)
    for row in rows:
        assert 0.0 < float(row["clip_coef"]) <= 1.0
        for key in ("frac_below_eps_pi", "frac_below_eps_head", "frac_adam_v_below_eps_pi", "frac_below_eps_pi_unclipped"):
            assert 0.0 <= float(row[key]) <= 1.0
        assert float(row["dtheta_head.last"]) > 0.0
        for g in POLICY_GROUPS:
            assert f"dtheta_{g}" in row
        # 기록한 세 항은 자르기 전 값이다. 분리형은 정책 쪽·가치 쪽 파라미터가 겹치지 않아 전체² = 정책 쪽² + 가치²다.
        if split:
            expect = (float(row["g_pi_side"]) ** 2 + float(row["g_val"]) ** 2) ** 0.5
            assert float(row["g_total"]) == pytest.approx(expect, rel=1e-4)
        assert float(row["g_total"]) <= float(row["g_pol"]) + float(row["g_ent"]) + float(row["g_val"]) + 1e-6
        leak = float(row["g_val_on_pi_side"])
        # 분리형에서는 가치 기울기가 정책 쪽에 들어가지 않는다. 공유형에서는 추출기로 들어간다.
        assert (leak == 0.0) if split else (leak > 0.0)
    with (tmp_path / "probe_rollouts.csv").open(encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 1


def test_probe_attributes_are_not_saved(tmp_path):
    probed = _model(ProbedMaskablePPO, split=True)
    probed.probe_dir = tmp_path
    probed.save(tmp_path / "m")
    loaded = MaskablePPO.load(tmp_path / "m.zip", device="cpu", n_steps=1, n_envs=1)
    assert getattr(loaded, "probe_dir", None) is None
    assert loaded.policy.share_features_extractor is False
