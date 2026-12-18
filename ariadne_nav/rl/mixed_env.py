"""학습 시나리오 여러 개를 섞은 환경. 판마다 시나리오와 시드를 뽑는다.

관측과 행동은 시나리오마다 같은 모양이다. 시나리오 이름은 관측에 들어가지 않고 기록(info)에만 남는다.
"""

from __future__ import annotations

from functools import partial
from typing import Any

import gymnasium as gym
import numpy as np

from ariadne_nav.env.ariadne_env import AriadneEnv
from ariadne_nav.rl.board_cache import ReplayWorld, Verdict

# 프로세스 사이로 넘기는 기록. 지도 같은 큰 값(view, graph, move_cost)은 넘기지 않는다.
LIGHT_INFO = ("outcome", "t", "action_replaced", "dt", "is_success", "delegated")


def _replay(verdicts: dict[int, Verdict], cfg: dict[str, Any], seed: int, hidden_seed: int | None = None):
    return ReplayWorld(cfg, seed, verdicts[seed], hidden_seed)


class MixedScenarioEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        scenarios: list[str],
        seeds: dict[str, list[int]],
        overrides: dict[str, Any] | None = None,
        verdicts: dict[str, dict[int, Verdict]] | None = None,
    ):
        super().__init__()
        if not scenarios or len(set(scenarios)) != len(scenarios):
            raise ValueError("시나리오는 비어 있지 않고 중복되지 않아야 합니다")
        for name in scenarios:
            if not seeds.get(name):
                raise ValueError(f"{name}: 사용할 맵 시드가 없습니다")
        self.scenarios = list(scenarios)
        self.seeds = {s: list(seeds[s]) for s in self.scenarios}
        self._seed_sets = {s: set(values) for s, values in self.seeds.items()}
        self.envs: dict[str, AriadneEnv] = {}
        for name in self.scenarios:
            env = AriadneEnv(name, overrides)
            if verdicts is not None:
                env.world_factory = partial(_replay, verdicts[name])
            self.envs[name] = env
        first = self.envs[self.scenarios[0]]
        for name, env in self.envs.items():
            if env.observation_space != first.observation_space or env.action_space != first.action_space:
                raise ValueError(f"{name}의 관측·행동 모양이 다른 시나리오와 다릅니다")
        self.observation_space = first.observation_space
        self.action_space = first.action_space
        self.current: AriadneEnv = first
        self.scenario = self.scenarios[0]
        self.board_seed = -1

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        """options로 scenario와 board_seed를 주면 그 판을 연다 (검증용). 아니면 무작위로 뽑는다."""
        super().reset(seed=seed)
        options = options or {}
        self.scenario = options.get("scenario") or self.scenarios[int(self.np_random.integers(len(self.scenarios)))]
        if self.scenario not in self.envs:
            raise ValueError(f"허용되지 않은 시나리오: {self.scenario}")
        pool = self.seeds[self.scenario]
        self.board_seed = int(options["board_seed"]) if "board_seed" in options else int(pool[int(self.np_random.integers(len(pool)))])
        if self.board_seed not in self._seed_sets[self.scenario]:
            raise ValueError(f"{self.scenario}/{self.board_seed}: 이 환경의 허용 시드가 아닙니다")
        self.current = self.envs[self.scenario]
        obs, info = self.current.reset(seed=self.board_seed)
        light = self._light(info)
        light["dt"] = 0
        return obs, light

    def step(self, action: int):
        if self.current.world is None:
            raise RuntimeError("reset을 먼저 호출해야 합니다")
        before = self.current.world.t
        obs, reward, terminated, truncated, info = self.current.step(action)
        light = self._light(info)
        light["dt"] = self.current.world.t - before
        return obs, reward, terminated, truncated, light

    def action_masks(self) -> np.ndarray:
        return self.current.action_masks()

    def _light(self, info: dict[str, Any]) -> dict[str, Any]:
        light = {k: info[k] for k in LIGHT_INFO if k in info}
        light["scenario"] = self.scenario
        light["board_seed"] = self.board_seed
        light["is_success"] = info.get("outcome") == "SUCCESS"
        return light

    def close(self) -> None:
        for env in self.envs.values():
            env.close()
