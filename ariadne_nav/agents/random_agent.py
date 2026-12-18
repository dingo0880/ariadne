"""무작위 에이전트. 고를 수 있는 후보 중 아무거나 고른다."""

from __future__ import annotations

from typing import Any

import numpy as np


class RandomAgent:
    def __init__(self, rng: np.random.Generator):
        self.rng = rng

    def act(self, obs: dict[str, np.ndarray], info: dict[str, Any]) -> int:
        return int(self.rng.choice(np.flatnonzero(info["action_mask"])))
