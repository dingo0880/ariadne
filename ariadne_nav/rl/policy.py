"""PPO 정책 신경망. 후보마다 점수를 매겨 고른다.

구조
1. 전체 지도(16×64×64)를 CNN으로 읽어 32×32 특징 지도를 만든다.
2. 그 특징 지도에서 후보가 놓인 자리의 값을 꺼낸다. 그래서 후보 주변이 어떤지(위험, 엄폐, 길)를
   후보마다 본다.
3. 후보 특징(env/candidate_obs.py)과 합쳐 후보 하나를 64개 값으로 요약한다.
4. 지도 전체 요약 + 확대 창(16×32×32) 요약 + 내 상태(체력 등 8개, 위치·걸음 7개) + 특징 지도에서
   꺼낸 내 자리의 값을 합쳐 상황 요약(256)을 만든다.
5. 후보마다 (상황 요약, 후보 요약)을 같은 작은 신경망에 넣어 점수 하나를 낸다. 고를 수 없는
   후보는 MaskablePPO가 가린다.

5번의 신경망은 모든 후보에 같은 것을 쓴다. 그래서 후보 순서를 바꾸면 점수도 같이 바뀌고,
"몇 번 후보"라는 번호에 기대지 않는다. 처음 보는 시나리오에서도 같은 기준으로 후보를 본다.
"""

from __future__ import annotations

from typing import Any

import torch
from gymnasium import spaces
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn


def conv(cin: int, cout: int, stride: int) -> nn.Module:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1), nn.ReLU())


def gather_at(fmap: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """fmap (B, C, H, W)에서 pos (B, K, 2, 0~1)가 가리키는 칸의 값 (B, K, C)."""
    b, c, h, w = fmap.shape
    rows = (pos[..., 0] * h).long().clamp(0, h - 1)
    cols = (pos[..., 1] * w).long().clamp(0, w - 1)
    index = (rows * w + cols).unsqueeze(1).expand(-1, c, -1)
    return fmap.flatten(2).gather(2, index).transpose(1, 2)


class AriadneExtractor(BaseFeaturesExtractor):
    """출력: [상황 요약 (context_dim) | 후보 요약 K개 (K × candidate_dim)]."""

    def __init__(self, observation_space: spaces.Dict, context_dim: int = 256, candidate_dim: int = 64):
        k, f = observation_space["cand"].shape
        super().__init__(observation_space, context_dim + k * candidate_dim)
        channels = observation_space["global"].shape[0]
        vector = observation_space["vector"].shape[0] + observation_space["self"].shape[0]
        self.num_candidates = k
        self.context_dim = context_dim
        self.candidate_dim = candidate_dim

        self.global_map = nn.Sequential(conv(channels, 32, 1), conv(32, 64, 2), conv(64, 64, 1))  # 64×32×32
        self.global_summary = nn.Sequential(conv(64, 64, 2), conv(64, 64, 2), nn.AdaptiveAvgPool2d(4), nn.Flatten())
        self.local = nn.Sequential(
            conv(channels, 32, 1), conv(32, 64, 2), conv(64, 64, 2), nn.AdaptiveAvgPool2d(4), nn.Flatten()
        )
        self.vector = nn.Sequential(nn.Linear(vector, 32), nn.ReLU())
        self.context = nn.Sequential(nn.Linear(64 * 16 * 2 + 64 + 32, context_dim), nn.ReLU())
        self.candidate = nn.Sequential(
            nn.Linear(64 + f, candidate_dim), nn.ReLU(), nn.Linear(candidate_dim, candidate_dim), nn.ReLU()
        )

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        fmap = self.global_map(obs["global"])
        here = gather_at(fmap, obs["self"][:, None, :2]).squeeze(1)
        mine = self.vector(torch.cat([obs["vector"], obs["self"]], dim=1))
        context = self.context(torch.cat([self.global_summary(fmap), self.local(obs["local"]), here, mine], dim=1))
        around = gather_at(fmap, obs["cand_pos"])
        cands = self.candidate(torch.cat([around, obs["cand"]], dim=2))
        return torch.cat([context, cands.flatten(1)], dim=1)


class CandidateHead(nn.Module):
    """후보마다 같은 신경망으로 점수를 낸다. 출력 (B, K)가 행동 확률의 로짓이다.

    맡기기 행동이 있으면 (11/29, CLAUDE.md 9장) 상황 요약에서 규칙마다 점수 하나를 내 뒤에 붙인다: (B, K + D).
    이 층은 0으로 시작한다. 맡기기가 없으면 층을 만들지 않아서 예전 저장본이 그대로 읽힌다.
    """

    def __init__(self, context_dim: int, num_candidates: int, candidate_dim: int, hidden: int = 128, num_delegates: int = 0):
        super().__init__()
        self.context_dim = context_dim
        self.k = num_candidates
        self.candidate_dim = candidate_dim
        last = nn.Linear(hidden, 1)
        # PPO 관례대로 처음에는 점수 차이를 작게 둬서 고르게 시도한다
        nn.init.orthogonal_(last.weight, gain=0.01)
        nn.init.zeros_(last.bias)
        self.score = nn.Sequential(nn.Linear(context_dim + candidate_dim, hidden), nn.ReLU(), last)
        self.delegate: nn.Linear | None = None
        if num_delegates > 0:
            self.delegate = nn.Linear(context_dim, num_delegates)
            nn.init.zeros_(self.delegate.weight)
            nn.init.zeros_(self.delegate.bias)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        context = latent[:, : self.context_dim]
        cands = latent[:, self.context_dim :].reshape(-1, self.k, self.candidate_dim)
        joined = torch.cat([context.unsqueeze(1).expand(-1, self.k, -1), cands], dim=2)
        scores = self.score(joined).squeeze(-1)
        if self.delegate is None:
            return scores
        return torch.cat([scores, self.delegate(context)], dim=1)


class CandidatePolicy(MaskableActorCriticPolicy):
    """MaskablePPO 정책. 행동 출력만 후보 점수로 바꾸고 나머지는 sb3 그대로다.

    가치(앞으로 받을 보상 예상)는 추출기 출력 전체를 MLP에 넣어 낸다.

    network.share_features_extractor (기본 true): false면 정책과 가치가 같은 모양의 추출기를 따로 쓴다
    (11/11 짧은 비교 실험). 그러면 가치 손실의 기울기가 정책 쪽 추출기에 들어가지 않는다.
    기본값이 true라 예전 설정·저장본은 그대로 공유형으로 읽힌다.
    """

    def __init__(self, *args: Any, network: dict[str, Any] | None = None, **kwargs: Any):
        network = network or {}
        kwargs.setdefault("share_features_extractor", bool(network.get("share_features_extractor", True)))
        kwargs.setdefault("features_extractor_class", AriadneExtractor)
        kwargs.setdefault(
            "features_extractor_kwargs",
            {"context_dim": int(network.get("context_dim", 256)), "candidate_dim": int(network.get("candidate_dim", 64))},
        )
        # 정책 쪽은 추출기 출력을 그대로 후보 점수기에 넘긴다 (pi=[]).
        kwargs.setdefault("net_arch", {"pi": [], "vf": [int(network.get("value_hidden", 256))]})
        kwargs.setdefault("activation_fn", nn.ReLU)
        super().__init__(*args, **kwargs)
        self._network = network

    def _build(self, lr_schedule) -> None:
        super()._build(lr_schedule)
        fx = self.features_extractor
        delegates = int(self.action_space.n) - fx.num_candidates
        if delegates < 0:
            raise ValueError(f"행동 수({self.action_space.n})가 후보 수({fx.num_candidates})보다 작습니다")
        self.action_net = CandidateHead(fx.context_dim, fx.num_candidates, fx.candidate_dim, num_delegates=delegates)
        # 행동 출력을 바꿨으니 최적화기를 다시 만든다. 그래야 새 점수기도 학습된다.
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    def _get_constructor_parameters(self) -> dict[str, Any]:
        data = super()._get_constructor_parameters()
        data["network"] = self._network
        return data
