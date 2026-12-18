"""학습한 PPO를 비교 기준과 같은 틀(act(obs, info))로 쓴다. 평가는 CPU에서 한다."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


class PPOAgent:
    """마스크 안에서 점수가 가장 높은 후보를 고른다 (평가 때는 무작위로 뽑지 않는다)."""

    def __init__(self, path: str | Path, threads: int = 1):
        import torch
        from sb3_contrib import MaskablePPO

        from ariadne_nav.rl.recurrent import is_recurrent

        torch.set_num_threads(threads)
        # LSTM 정책 L (11/29)은 판단 사이에 기억을 넘긴다. 판의 첫 판단(info["first_decision"])에서 비운다.
        self.recurrent = is_recurrent(path)
        self._state = None
        # 평가에는 학습용 수집 버퍼가 필요 없다. 저장된 크기(n_steps 256 × 판 15개)로 만들면 프로세스마다
        # 1GB 넘게 잡아서 여러 프로세스로 평가할 때 메모리가 모자란다 (11/11). 1×1로 만든다. 정책 가중치와 예측은 그대로다.
        if self.recurrent:
            from sb3_contrib import RecurrentPPO

            self.model = RecurrentPPO.load(str(path), device="cpu", n_steps=1, n_envs=1)
        else:
            self.model = MaskablePPO.load(str(path), device="cpu", n_steps=1, n_envs=1)
        keys = set(self.model.observation_space.spaces)
        if not {"cand", "cand_pos", "self"} <= keys:
            raise ValueError("후보 특징·내 상태가 없는 모델입니다")

    def act(self, obs: dict[str, np.ndarray], info: dict[str, Any]) -> int:
        if "cand" not in obs:
            raise ValueError("관측에 후보 특징이 없습니다. obs.candidate_features를 켜고 돌리세요")
        if self.recurrent:
            if "mask" not in obs:
                raise ValueError("LSTM 정책은 관측에 마스크가 필요합니다. obs.include_action_mask를 켜고 돌리세요")
            start = bool(info.get("first_decision", False))
            if start:
                self._state = None
            elif self._state is None:
                raise RuntimeError("판의 첫 판단 없이 LSTM 정책을 불렀습니다")
            action, self._state = self.model.predict(obs, state=self._state, episode_start=np.array([start]),
                                                     deterministic=True)
            return int(action)
        # 맡기기 행동이 있는 모델은 후보 + 맡기기 마스크(policy_mask)를 쓴다 (11/29)
        action, _ = self.model.predict(obs, action_masks=info.get("policy_mask", info["action_mask"]), deterministic=True)
        return int(action)
