"""위험 필터 점검. 필터 때문에 살 길이 없어지는 일이 얼마나 있는지 센다.

Greedy로 한 판을 돌리면서 판단마다 본다. 신이 볼 때 살 수 있는 상태인데, 남은 후보로는
살 길이 없고 걸러진 후보로는 살 길이 있으면 필터가 막은 것으로 친다. 후보를 고르면 실제로는
다음 판단 시점까지만 가므로, 그만큼만 걸어 본 뒤의 상태로 판정한다. 새 위험을 발견해서 일찍
다시 고르는 경우는 넣지 않는다. 그 경우 에이전트에게 선택지가 더 생길 뿐이다.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from ariadne_nav.agents.greedy import Greedy
from ariadne_nav.agents.oracle import Oracle, State
from ariadne_nav.core.pathing import plan_path
from ariadne_nav.env.ariadne_env import AriadneEnv


@dataclass
class FilterResult:
    decisions: int = 0
    blocked: int = 0
    fallbacks: int = 0


def _survives(env: AriadneEnv, oracle: Oracle, state: State, cell, risk: np.ndarray) -> bool:
    world = env.world
    target = (int(cell[0]), int(cell[1]))
    path = plan_path(world.known_cost, state.pos, target, risk, world.risk_weight, world.graph)
    if target != state.pos and not path:
        return False
    after = oracle.advance(state, path, int(env.cfg["action"]["replan_every"]))
    return after is not None and oracle.solvable(after)


def check_seed(task: tuple[str, int]) -> FilterResult:
    scenario, seed = task
    env = AriadneEnv(scenario)
    obs, info = env.reset(seed=seed)
    agent = Greedy(env.cfg)
    oracle = Oracle(env.cfg, seed)
    result = FilterResult()
    done = False
    while not done:
        world = env.world
        state = State(world.t, world.pos, world.hp, world.budget, world.path[0] if world.path else None)
        if oracle.solvable(state):
            result.decisions += 1
            risk = info["view"].risk_map()
            cells = info["candidates"]
            kept = np.flatnonzero(info["action_mask"])
            dropped = np.flatnonzero(info["candidate_valid"] & ~info["action_mask"])
            # 걸러진 후보가 없으면 필터가 막았을 리 없다
            if dropped.size and not any(_survives(env, oracle, state, cells[i], risk) for i in kept):
                if any(_survives(env, oracle, state, cells[i], risk) for i in dropped):
                    result.blocked += 1
        obs, _, done, _, info = env.step(agent.act(obs, info))
    result.fallbacks = env.candidates.filter_fallbacks
    return result


def run_filter_check(scenario: str, seeds, workers: int | None = None) -> list[FilterResult]:
    tasks = [(scenario, int(s)) for s in seeds]
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    if workers == 1:
        return [check_seed(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(check_seed, tasks, chunksize=4))
