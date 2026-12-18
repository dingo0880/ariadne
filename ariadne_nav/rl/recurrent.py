"""기억이 있는 정책 (LSTM, 실험 L, 11/29 사용자 결정). CLAUDE.md 9장 "기억 있는 정책".

B(`policy.CandidatePolicy`)와 같은 추출기·후보 점수기·가치 MLP를 쓰고, 상황 요약(context)에만 LSTM을 단다.

    context' = context + memory(LSTM(context))

- memory는 0으로 시작하는 선형층이다. 그래서 학습 전 행동 확률과 가치가 LSTM이 없는 B와 같다
  (`probe.copy_initial`이 B의 학습 전 모델을 복사한다. E·H·M과 같은 방식).
- 후보 요약은 LSTM을 거치지 않는다. 후보를 보는 기준은 B와 같고, 기억은 "지금 어떤 상황인가"에만 들어간다.
- 정책·가치가 LSTM을 따로 쓴다 (B처럼 추출기도 따로).
- sb3-contrib의 RecurrentPPO는 행동 마스크를 받지 않는다. 그래서 마스크를 관측(`obs["mask"]`,
  `obs.include_action_mask`)으로 받아 정책 안에서 가린다. MaskablePPO와 같게 막힌 행동의 로짓을 −1e8로 둔다.
  마스크는 MaskablePPO가 받던 `action_masks()`와 같은 공개 정보다.
- 판단 하나가 LSTM 한 걸음이다. 판이 바뀌면 기억을 0으로 되돌린다 (RecurrentPPO의 episode_starts).
"""

from __future__ import annotations

from typing import Any

import torch as th
from sb3_contrib.common.recurrent.policies import RecurrentActorCriticPolicy
from sb3_contrib.common.recurrent.type_aliases import RNNStates
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import MlpExtractor
from torch import nn

from ariadne_nav.rl.policy import AriadneExtractor, CandidateHead

MASK_KEY = "mask"
MASKED_LOGIT = -1e8


class RecurrentCandidatePolicy(RecurrentActorCriticPolicy):
    def __init__(self, observation_space, action_space, lr_schedule, network: dict[str, Any] | None = None, **kwargs: Any):
        network = network or {}
        if MASK_KEY not in observation_space.spaces:
            raise ValueError("LSTM 정책은 관측에 행동 마스크가 필요합니다 (obs.include_action_mask: true)")
        kwargs.setdefault("share_features_extractor", bool(network.get("share_features_extractor", True)))
        kwargs.setdefault("features_extractor_class", AriadneExtractor)
        kwargs.setdefault(
            "features_extractor_kwargs",
            {"context_dim": int(network.get("context_dim", 256)), "candidate_dim": int(network.get("candidate_dim", 64))},
        )
        kwargs.setdefault("net_arch", {"pi": [], "vf": [int(network.get("value_hidden", 256))]})
        kwargs.setdefault("activation_fn", nn.ReLU)
        kwargs.setdefault("lstm_hidden_size", int(network.get("lstm_hidden", 128)))
        kwargs.setdefault("enable_critic_lstm", True)
        kwargs.setdefault("shared_lstm", False)
        super().__init__(observation_space, action_space, lr_schedule, **kwargs)
        self._network = network
        fx = self.pi_features_extractor
        c, h, layers = fx.context_dim, self.lstm_output_dim, self.lstm_actor.num_layers
        # 부모가 만든 LSTM은 추출기 출력 전체를 받는다. 상황 요약만 받게 다시 만든다.
        self.lstm_actor = nn.LSTM(c, h, num_layers=layers, **self.lstm_kwargs)
        self.lstm_critic = nn.LSTM(c, h, num_layers=layers, **self.lstm_kwargs)
        self.memory_pi = nn.Linear(h, c)
        self.memory_vf = nn.Linear(h, c)
        for layer in (self.memory_pi, self.memory_vf):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    # 구조 ------------------------------------------------------------------------------

    def _build_mlp_extractor(self) -> None:
        # B와 같다: 정책은 추출기 출력(상황 요약 + 후보 요약)을 그대로, 가치는 그 전체를 MLP에 넣는다
        self.mlp_extractor = MlpExtractor(self.features_dim, net_arch=self.net_arch, activation_fn=self.activation_fn,
                                          device=self.device)

    def _build(self, lr_schedule) -> None:
        super()._build(lr_schedule)
        fx = self.features_extractor
        delegates = int(self.action_space.n) - fx.num_candidates
        if delegates < 0:
            raise ValueError(f"행동 수({self.action_space.n})가 후보 수({fx.num_candidates})보다 작습니다")
        self.action_net = CandidateHead(fx.context_dim, fx.num_candidates, fx.candidate_dim, num_delegates=delegates)

    def _get_constructor_parameters(self) -> dict[str, Any]:
        data = super()._get_constructor_parameters()
        data["network"] = self._network
        return data

    # 계산 ------------------------------------------------------------------------------

    def _remember(self, features: th.Tensor, states, starts: th.Tensor, lstm: nn.LSTM, memory: nn.Linear):
        c = self.pi_features_extractor.context_dim
        context = features[:, :c]
        out, states = self._process_sequence(context, states, starts, lstm)
        return th.cat([context + memory(out), features[:, c:]], dim=1), states

    def _distribution(self, latent_pi: th.Tensor, obs: dict[str, th.Tensor]):
        logits = self.action_net(self.mlp_extractor.forward_actor(latent_pi))
        allowed = obs[MASK_KEY] > 0.5
        logits = th.where(allowed, logits, th.full_like(logits, MASKED_LOGIT))
        return self.action_dist.proba_distribution(action_logits=logits)

    def _both(self, obs):
        features = self.extract_features(obs)
        return (features, features) if self.share_features_extractor else features

    def forward(self, obs, lstm_states: RNNStates, episode_starts: th.Tensor, deterministic: bool = False):
        pi_f, vf_f = self._both(obs)
        latent_pi, s_pi = self._remember(pi_f, lstm_states.pi, episode_starts, self.lstm_actor, self.memory_pi)
        latent_vf, s_vf = self._remember(vf_f, lstm_states.vf, episode_starts, self.lstm_critic, self.memory_vf)
        values = self.value_net(self.mlp_extractor.forward_critic(latent_vf))
        distribution = self._distribution(latent_pi, obs)
        actions = distribution.get_actions(deterministic=deterministic)
        log_prob = distribution.log_prob(actions)
        actions = actions.reshape((-1, *self.action_space.shape))
        return actions, values, log_prob, RNNStates(s_pi, s_vf)

    def get_distribution(self, obs, lstm_states, episode_starts):
        features = super(ActorCriticPolicy, self).extract_features(obs, self.pi_features_extractor)
        latent_pi, states = self._remember(features, lstm_states, episode_starts, self.lstm_actor, self.memory_pi)
        return self._distribution(latent_pi, obs), states

    def predict_values(self, obs, lstm_states, episode_starts):
        features = super(ActorCriticPolicy, self).extract_features(obs, self.vf_features_extractor)
        latent_vf, _ = self._remember(features, lstm_states, episode_starts, self.lstm_critic, self.memory_vf)
        return self.value_net(self.mlp_extractor.forward_critic(latent_vf))

    def evaluate_actions(self, obs, actions, lstm_states: RNNStates, episode_starts: th.Tensor):
        pi_f, vf_f = self._both(obs)
        latent_pi, _ = self._remember(pi_f, lstm_states.pi, episode_starts, self.lstm_actor, self.memory_pi)
        latent_vf, _ = self._remember(vf_f, lstm_states.vf, episode_starts, self.lstm_critic, self.memory_vf)
        distribution = self._distribution(latent_pi, obs)
        values = self.value_net(self.mlp_extractor.forward_critic(latent_vf))
        return values, distribution.log_prob(actions), distribution.entropy()


def is_recurrent(path) -> bool:
    """저장본이 이 LSTM 정책인지 (정책 클래스의 모듈 이름으로 본다)."""
    import json
    import zipfile

    with zipfile.ZipFile(str(path)) as z:
        data = json.loads(z.read("data"))
    return data.get("policy_class", {}).get("__module__") == __name__
