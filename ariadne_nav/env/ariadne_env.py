"""gymnasium 환경. 행동은 후보 중간목표 하나를 고르는 것이다."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ariadne_nav.config import list_scenarios, load_config
from ariadne_nav.core.world import Outcome, World
from ariadne_nav.env.candidate_obs import (
    NUM_CANDIDATE_FEATURES,
    NUM_PATH_RISK_FEATURES,
    NUM_RECENT_FEATURES,
    NUM_SELF_FEATURES,
    candidate_features,
    candidate_positions,
    chosen_near,
    path_risk_features,
    path_risk_raw,
    plan_search,
    self_features,
    visit_trace,
    walked_ahead,
)
from ariadne_nav.env.candidates import ForwardCandidates, SpacedCandidates
from ariadne_nav.env.observation import NUM_CHANNELS, VECTOR_SIZE, ObservationBuilder


DEATHS = (Outcome.DEAD_INSTANT, Outcome.DEAD_LETHAL, Outcome.DEAD_HAZARD, Outcome.DEAD_ZONE)
# 맡기기 행동으로 부를 수 있는 규칙 (11/29, 고정한 비교 기준과 Greedy)
DELEGATE_RULES = ("greedy", "chain_d1", "escape_v4")


class AriadneEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 8}

    def __init__(
        self,
        scenario: str = "step1_demo",
        overrides: dict[str, Any] | None = None,
        render_mode: str | None = None,
    ):
        super().__init__()
        self.cfg = load_config(scenario, overrides)
        self.render_mode = render_mode
        obs = self.cfg["obs"]
        g, l = int(obs["global_size"]), int(obs["local_size"])
        self.num_candidates = int(self.cfg["action"]["num_candidates"])
        self.replan_every = int(self.cfg["action"]["replan_every"])
        k = self.num_candidates
        boxes = {
            "global": spaces.Box(0.0, 1.0, (NUM_CHANNELS, g, g), np.float32),
            "local": spaces.Box(0.0, 1.0, (NUM_CHANNELS, l, l), np.float32),
            "vector": spaces.Box(0.0, 1.0, (VECTOR_SIZE,), np.float32),
        }
        # RL용 후보 특징과 내 상태 (env/candidate_obs.py). 비교 기준 평가에서는 꺼져 있어 관측이 그대로다.
        self.candidate_obs = bool(obs.get("candidate_features", False))
        # 후보마다 경로 위 위험 합·최대 (11/10). 후보 특징이 켜졌을 때만 붙는다.
        self.path_risk = self.candidate_obs and bool(obs.get("candidate_path_risk", False))
        self.path_risk_scale = float(obs.get("path_risk_scale", 1.0))
        # 후보마다 최근 이동 기록 2개 (11/24). 후보 특징이 켜졌을 때만 경로 위험 뒤에 붙는다.
        self.recent = self.candidate_obs and bool(obs.get("candidate_recent", False))
        self.recent_tau = float(obs.get("recent_tau_ticks", 32.0))
        self.recent_ahead = int(obs.get("recent_ahead_cells", 8))
        if self.recent and (self.recent_tau <= 0.0 or self.recent_ahead < 1):
            raise ValueError("recent_tau_ticks는 양수, recent_ahead_cells는 1 이상이어야 합니다")
        # self 맨 뒤에 직전 판단 대비 체력 변화 (11/26). 후보 특징이 켜졌을 때만 붙는다.
        self.hp_change = self.candidate_obs and bool(obs.get("self_hp_change", False))
        if self.candidate_obs:
            width = NUM_CANDIDATE_FEATURES + (NUM_PATH_RISK_FEATURES if self.path_risk else 0)
            width += NUM_RECENT_FEATURES if self.recent else 0
            boxes["cand"] = spaces.Box(-1.0, 1.0, (k, width), np.float32)
            boxes["cand_pos"] = spaces.Box(0.0, 1.0, (k, 2), np.float32)
            boxes["self"] = spaces.Box(-1.0, 1.0, (NUM_SELF_FEATURES + int(self.hp_change),), np.float32)
        self.observation_space = spaces.Dict(boxes)
        # 맡기기 행동 (11/29, CLAUDE.md 9장). 규칙마다 행동 하나. 고르면 그 판단 한 번만 규칙이 후보를 고른다.
        self.delegates = [str(m) for m in (self.cfg["action"].get("delegate") or [])]
        unknown = set(self.delegates) - set(DELEGATE_RULES)
        if unknown or len(set(self.delegates)) != len(self.delegates):
            raise ValueError(f"맡길 수 있는 규칙은 {DELEGATE_RULES} 중 겹치지 않게: {self.delegates}")
        self._delegate_agents: dict[str, Any] | None = None
        self.action_space = spaces.Discrete(k + len(self.delegates))
        # 행동 마스크를 관측에도 넣는다 (11/29 LSTM 정책 L). RecurrentPPO는 마스크를 따로 받지 않아서 정책 안에서 가린다.
        # action_masks()와 같은 값이고, 기본은 꺼져 있어 다른 모델의 관측은 그대로다.
        self.mask_obs = bool(obs.get("include_action_mask", False))
        if self.mask_obs:
            self.observation_space = spaces.Dict({**boxes, "mask": spaces.Box(0.0, 1.0, (k + len(self.delegates),), np.float32)})
        # 진행 보상 (11/29, CLAUDE.md 9장). 0이면 끈다.
        rcfg = self.cfg["reward"]
        self.shaping = float(rcfg.get("progress_shaping", 0.0))
        self.shaping_gamma = float(rcfg.get("shaping_gamma", 0.999))
        if self.shaping < 0.0 or not 0.0 < self.shaping_gamma <= 1.0:
            raise ValueError("progress_shaping은 0 이상, shaping_gamma는 (0, 1]이어야 합니다")
        self._start_gap: float | None = None
        self._phi = 0.0
        self.world: World | None = None
        self._next_seed = 0
        # 판을 만드는 함수. 학습 판 캐시가 기록한 출발지 판정을 재생할 때 바꾼다.
        self.world_factory: Callable[..., World] = World
        if self.cfg["board"].get("generator") == "pubg":
            # 배그 재현 판 (11/29). 엔진 파일을 고치지 않으려고 World를 상속한 세계를 쓴다
            from ariadne_nav.pubg.world import PubgWorld

            self.world_factory = PubgWorld
        # 틱마다 불린다. GIF를 만들 때 쓴다.
        self.on_tick: Callable[[World], None] | None = None

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        if seed is None:
            seed = self._next_seed
        self._next_seed = seed + 1
        hidden_seed = (options or {}).get("hidden_seed")
        self.world = self.world_factory(self.cfg, seed, hidden_seed=hidden_seed)
        self.builder = ObservationBuilder(self.world.board, self.cfg)
        self.candidates = self._make_candidates()
        # 내가 지나온 기록 (최근 이동 기록 특징용). 칸에 들어간 (틱, 평탄한 칸 번호)와 고른 (틱, 중간목표).
        self._width = self.world.board.shape[1]
        self._visits: list[tuple[int, int]] = [(self.world.t, self._flat(self.world.pos))]
        self._choices: list[tuple[int, tuple[int, int]]] = []
        # 직전 판단 때 체력 (체력 변화 입력용). 첫 판단의 변화는 0이다.
        self._hp_before = float(self.world.hp)
        out = self._observe()
        # 판의 첫 판단 (기억이 있는 정책이 기억을 비울 때 쓴다, 11/29)
        out[1]["first_decision"] = True
        # 진행 보상의 기준: 출발 때 목표까지 지형 시간 (공개 정보)
        self._start_gap = self._goal_gap()
        self._phi = self._potential()
        return out

    def _goal_gap(self) -> float | None:
        """지금 칸에서 목표까지 지형 시간 (알려진 이동 비용). 목표형이 아니면 None."""
        to_goal = getattr(self.candidates, "to_goal", None)
        if self.world.mode != "goal" or to_goal is None:
            return None
        return float(to_goal[self.world.pos])

    def _potential(self) -> float:
        """Φ = −(목표까지 지형 시간 ÷ 출발 때 값), 0~2로 자른다. 끈 경우와 끝난 상태는 0이다."""
        start = self._start_gap
        if self.shaping == 0.0 or self.world.done or start is None or not np.isfinite(start) or start <= 0.0:
            return 0.0
        gap = self._goal_gap()
        ratio = 2.0 if gap is None or not np.isfinite(gap) else min(max(gap / start, 0.0), 2.0)
        return -ratio

    def _flat(self, cell) -> int:
        return int(cell[0]) * self._width + int(cell[1])

    def _make_candidates(self) -> SpacedCandidates:
        world = self.world
        threshold = float(self.cfg["action"]["risk_filter_threshold"])
        if world.mode == "goal":
            reach = world.board.cells_for(float(self.cfg["action"]["reach_m"]))
            return ForwardCandidates(
                world.reachable, self.builder.grid, self.num_candidates, threshold,
                world.board.move_cost, world.goal, reach, world.graph,
                world.board.floors, world.board.cell_m,
            )
        return SpacedCandidates(world.reachable, self.builder.grid, self.num_candidates, threshold)

    def _observe(self) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        view = self.world.public_view()
        if view.known_blocked is not None and isinstance(self.candidates, ForwardCandidates):
            self.candidates.refresh(self.world.known_cost, view.known_blocked)
        self._cells, mask = self.candidates.generate(view)
        info = {
            "action_mask": mask,
            "candidates": self._cells.copy(),
            "candidate_valid": self.candidates.last_valid.copy(),
            "outcome": self.world.outcome.name,
            "t": self.world.t,
            # 규칙 기반 에이전트가 쓰는 공개 정보. 숨은 정보는 들어 있지 않다.
            "view": view,
            "move_cost": self.world.known_cost,
            "graph": self.world.graph,
        }
        self._mask = mask
        if isinstance(self.candidates, ForwardCandidates):
            info["to_goal"] = self.candidates.to_goal
            info["nodes"] = self.candidates.nodes
            if self.world.board.floors is not None:
                # 건물은 판 위의 거리가 실제 거리가 아니어서 층을 따진 거리를 준다. 지형만 쓴 공개 정보다.
                h, w = self.world.board.shape
                rows, cols = np.mgrid[0:h, 0:w]
                info["goal_gap"] = self.candidates._gap(rows, cols, self.world.goal)
        obs = self.builder.build(view)
        if self.candidate_obs:
            obs.update(self._candidate_obs(view, mask))
        if self.delegates:
            # 정책이 쓰는 마스크 (후보 K개 + 맡기기). 규칙은 후보 K개의 마스크(action_mask)를 그대로 쓴다.
            info["policy_mask"] = self.action_masks()
            self._last = (obs, info)
        if self.mask_obs:
            obs["mask"] = self.action_masks().astype(np.float32)
        return obs, info

    def _candidate_obs(self, view, mask: np.ndarray) -> dict[str, np.ndarray]:
        world = self.world
        cells = self._cells
        to_goal = getattr(self.candidates, "to_goal", None)
        limit = None
        if to_goal is not None and np.isfinite(to_goal[view.pos]):
            # 후보는 목표보다 멀지 않다. 그보다 먼 칸은 재지 않아 시간을 아낀다.
            limit = 2.0 * float(to_goal[view.pos]) + 1.0
        travel = world.graph.times(world.known_cost, view.pos, limit=limit)
        if isinstance(self.candidates, ForwardCandidates):
            gap = self.candidates._gap(cells[:, 0], cells[:, 1], view.pos)
            reach = float(self.candidates.reach)
        else:
            gap = np.hypot(cells[:, 0] - view.pos[0], cells[:, 1] - view.pos[1])
            reach = max(world.board.shape) / 4.0
        floors = world.board.floors
        grid = self.builder.grid
        cand = candidate_features(cells, mask, view, to_goal, travel, gap, reach, floors)
        search = None
        if self.path_risk or self.recent:
            risk = view.risk_map()
            search = plan_search(world.graph, world.known_cost, risk, world.risk_weight, view.pos)
        if self.path_risk:
            sums, maxs = path_risk_raw(world.graph, world.known_cost, risk, world.risk_weight, view.pos, cells, search=search)
            cand = np.concatenate([cand, path_risk_features(sums, maxs, self.path_risk_scale)], axis=1)
        if self.recent:
            cand = np.concatenate([cand, self._recent_features(view, search)], axis=1)
        mine = self_features(view.pos, world.path, world.budget, world.board.move_cost, grid, floors)
        if self.hp_change:
            # 직전 판단 대비 체력 변화 (11/26). _observe는 판단마다 한 번 불린다.
            change = (float(view.hp) - self._hp_before) / float(view.max_hp)
            self._hp_before = float(view.hp)
            mine = np.append(mine, np.float32(np.clip(change, -1.0, 1.0)))
        return {
            "cand": cand,
            "cand_pos": candidate_positions(cells, grid),
            "self": mine,
        }

    def _recent_features(self, view, search) -> np.ndarray:
        """(K, 2) 길 앞쪽 되밟음, 비슷한 후보 고른 정도 (CLAUDE.md 9장). 내 이동 기록만 쓴다."""
        world = self.world
        cells = self._cells
        trace = visit_trace(self._visits, world.t, self.recent_tau, world.known_cost.size)
        ahead = walked_ahead(search, world.known_cost, view.pos, cells, trace, self.recent_ahead)
        if isinstance(self.candidates, ForwardCandidates):
            gap = self.candidates._gap
        else:
            def gap(rows, cols, cell):
                return np.hypot(rows - cell[0], cols - cell[1])
        near = chosen_near(self._choices, world.t, self.recent_tau, cells, float(self.builder.grid.block), gap)
        return np.stack([ahead, near], axis=1).astype(np.float32)

    def candidate_path_risk_raw(self, view=None) -> tuple[np.ndarray, np.ndarray]:
        """지금 후보들의 경로 위 위험 합과 최댓값 (변환 전). 공개 정보만 쓴다."""
        world = self.world
        view = view or world.public_view()
        return path_risk_raw(world.graph, world.known_cost, view.risk_map(), world.risk_weight, view.pos, self._cells)

    def action_masks(self) -> np.ndarray:
        """고를 수 있는 후보. sb3-contrib의 MaskablePPO가 이 이름으로 부른다.

        맡기기 행동이 있으면 뒤에 붙는다. 고를 수 있는 후보가 하나라도 있으면 맡기기도 고를 수 있다.
        """
        if not self.delegates:
            return self._mask.copy()
        return np.concatenate([self._mask, np.full(len(self.delegates), bool(self._mask.any()))])

    def _delegate(self, index: int) -> int:
        """맡기기 행동 → 그 규칙이 고른 후보 번호. 규칙은 판단 사이에 기억이 없다."""
        if self._delegate_agents is None:
            from ariadne_nav.eval.runner import make_agent  # 순환 import를 피한다

            self._delegate_agents = {m: make_agent(m, self.cfg, 0) for m in self.delegates}
        obs, info = self._last
        return int(self._delegate_agents[self.delegates[index]].act(obs, info))

    def step(self, action: int):
        if self.world is None:
            raise RuntimeError("reset을 먼저 호출해야 합니다")
        rcfg = self.cfg["reward"]
        action = int(action)
        delegated = ""
        if action >= self.num_candidates:
            delegated = self.delegates[action - self.num_candidates]
            action = self._delegate(action - self.num_candidates)
        # 마스크가 막은 후보는 고를 수 없다. 받으면 고를 수 있는 첫 후보로 바꾼다.
        replaced = not bool(self._mask[action])
        if replaced:
            action = int(np.flatnonzero(self._mask)[0])
        r, c = self._cells[action]
        self.world.set_subgoal((int(r), int(c)))
        self._choices.append((self.world.t, (int(r), int(c))))

        reward = 0.0
        for _ in range(self.replan_every):
            here = self.world.pos
            events = self.world.tick()
            if self.world.pos != here:
                self._visits.append((self.world.t, self._flat(self.world.pos)))
            if self.on_tick is not None:
                self.on_tick(self.world)
            reward += float(rcfg["damage_scale"]) * events.damage
            dead = self.world.outcome in DEATHS
            if events.stage_up and not dead:
                reward += float(rcfg["stage_survived"])
            if self.world.done or events.arrived or events.discovered:
                break

        outcome = self.world.outcome
        if outcome in DEATHS:
            reward += float(rcfg["death"])
        elif outcome is Outcome.SUCCESS and self.world.mode == "goal":
            reward += float(rcfg["goal_reached"])
        elif outcome is Outcome.TIMEOUT:  # 목표형에서만 난다
            reward += float(rcfg["timeout"])

        obs, info = self._observe()
        info["action_replaced"] = replaced
        info["delegated"] = delegated
        if self.shaping:
            phi = self._potential()  # _observe가 알려진 잔해를 반영한 뒤의 값
            term = self.shaping * (self.shaping_gamma * phi - self._phi)
            reward += term
            info["shaping"] = term
            self._phi = phi
        return obs, reward, self.world.done, False, info

    def render(self):
        from ariadne_nav.viz.render import render_rgb

        return render_rgb(self.world, "oracle")


def _env_id(scenario: str) -> str:
    return "Ariadne-" + "".join(part.capitalize() for part in scenario.split("_")) + "-v0"


def register_envs() -> None:
    for name in list_scenarios():
        gym.register(
            id=_env_id(name),
            entry_point="ariadne_nav.env.ariadne_env:AriadneEnv",
            kwargs={"scenario": name},
        )


register_envs()
