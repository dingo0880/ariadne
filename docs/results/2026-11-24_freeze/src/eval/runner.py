"""에피소드를 돌리고 결과를 모은다."""

from __future__ import annotations

import os
import time
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ariadne_nav.agents.center import Center
from ariadne_nav.agents.chain_survival import ChainSurvival
from ariadne_nav.agents.escape_count import EscapeCount
from ariadne_nav.agents.escape_count_v4 import EscapeCountV4
from ariadne_nav.agents.greedy import Greedy
from ariadne_nav.agents.oracle import Oracle, State, play_plan
from ariadne_nav.agents.random_agent import RandomAgent
from ariadne_nav.config import load_config
from ariadne_nav.core.world import Outcome, World
from ariadne_nav.env.ariadne_env import AriadneEnv
from ariadne_nav.hazards.layers import PointLayer

ORDER = (
    Outcome.SUCCESS,
    Outcome.DEAD_INSTANT,
    Outcome.DEAD_LETHAL,
    Outcome.DEAD_HAZARD,
    Outcome.DEAD_ZONE,
    Outcome.ENDED_OUTSIDE,
    Outcome.TIMEOUT,
    Outcome.ORACLE_UNSOLVABLE,
)
# 표에 쓰는 순서. 판마다 돌리는 방법은 아래 두 묶음이다.
METHODS = ("random", "greedy", "center", "escape_k1", "escape_k2", "escape_v2_k1", "escape_v2_k2", "oracle")
# 보고서 표의 순서. 학습한 PPO는 make_agent로 만들지 않고 eval/step5.py가 넣는다.
ALL_METHODS = METHODS[:-1] + ("ppo", "oracle")
SURVIVAL_METHODS = ("random", "greedy", "center", "escape_k1", "escape_k2", "oracle")
# 가운데로 가기는 원이 줄어드는 판에서만 뜻이 있다
GOAL_METHODS = ("random", "greedy", "escape_k1", "escape_k2", "oracle")
GOAL_METHODS_V2 = ("random", "greedy", "escape_k1", "escape_k2", "escape_v2_k1", "escape_v2_k2", "oracle")
LABELS = {
    "random": "Random",
    "greedy": "Greedy",
    "center": "가운데로 가기",
    "escape_k1": "EscapeCount k=1",
    "escape_k2": "EscapeCount k=2",
    "escape_v2_k1": "EscapeCount v2 k=1",
    "escape_v2_k2": "EscapeCount v2 k=2",
    "ppo": "PPO",
    "oracle": "신 (Oracle)",
}


@dataclass
class Episode:
    seed: int
    outcome: Outcome
    ticks: int
    hp: float
    mine_on_map: bool | None
    method: str = "random"
    dead_tick: int | None = None
    decide_ms: float = field(default=0.0, compare=False)
    decisions: int = 0
    killer: str | None = None

    @property
    def success(self) -> bool:
        return self.outcome is Outcome.SUCCESS

    @property
    def dead_end(self) -> bool:
        return self.dead_tick is not None


def make_agent(method: str, cfg: dict[str, Any], seed: int):
    if method == "random":
        return RandomAgent(np.random.default_rng(seed))
    if method == "greedy":
        return Greedy(cfg)
    if method == "center":
        return Center(cfg)
    if method == "escape_k1":
        return EscapeCount(cfg, 1)
    if method == "escape_k2":
        return EscapeCount(cfg, 2)
    if method in ("escape_v2_k1", "escape_v2_k2"):
        return EscapeCount(cfg, int(method[-1]), float(cfg["escape"]["forward_share"]))
    if method in ("chain_d0", "chain_d1"):
        # 이어질 가능성 규칙 (11/20). d0은 후보까지만, d1은 목표까지 이어서 본다
        return ChainSurvival(cfg, lookahead=method == "chain_d1")
    if method == "escape_v4":
        # 가능성 규칙 d1 점수 먼저, 가려지지 않으면 살아남는 선택지 기대 개수 (11/24). 전진 필터는 v2와 같은 값
        return EscapeCountV4(cfg, float(cfg["escape"]["forward_share"]))
    raise ValueError(f"알 수 없는 방법: {method}")


def _mine_on_map(world: World) -> bool | None:
    """지뢰로 죽었다면 그 지뢰가 사전 지도에 있었는지 본다."""
    if world.outcome is not Outcome.DEAD_INSTANT:
        return None
    for layer in world.layers:
        if isinstance(layer, PointLayer) and layer.touched(world.pos):
            return layer.prior is not None and bool(layer.prior[world.pos] > 0.0)
    return None


def play(
    scenario: str,
    method: str,
    seed: int,
    overrides: dict[str, Any] | None = None,
    on_tick: Callable[[World], None] | None = None,
    agent: Any | None = None,
    world_factory: Callable[..., World] | None = None,
) -> tuple[Episode, AriadneEnv, list[State]]:
    """agent를 주면 그 에이전트로 둔다 (학습한 PPO). world_factory는 판 캐시를 재생할 때 준다."""
    env = AriadneEnv(scenario, overrides)
    if world_factory is not None:
        env.world_factory = world_factory
    trace: list[State] = []

    def record(world: World) -> None:
        if world.hp > 0.0:
            trace.append(State(world.t, world.pos, world.hp, world.budget, world.path[0] if world.path else None))
        if on_tick is not None:
            on_tick(world)

    env.on_tick = record
    obs, info = env.reset(seed=seed)
    trace.append(State(0, env.world.pos, env.world.hp, 0.0))
    if agent is None:
        agent = make_agent(method, env.cfg, seed)
    done = False
    spent = 0.0
    decisions = 0
    while not done:
        start = time.perf_counter()
        action = agent.act(obs, info)
        spent += time.perf_counter() - start
        decisions += 1
        obs, _, done, _, info = env.step(action)
    w = env.world
    episode = Episode(
        seed, w.outcome, w.t, w.hp, _mine_on_map(w), method,
        decide_ms=spent / max(decisions, 1) * 1e3, decisions=decisions, killer=w.killer,
    )
    return episode, env, trace


def play_random(
    scenario: str,
    seed: int,
    overrides: dict[str, Any] | None = None,
    on_tick: Callable[[World], None] | None = None,
) -> tuple[Episode, AriadneEnv]:
    episode, env, _ = play(scenario, "random", seed, overrides, on_tick)
    return episode, env


def run_random(
    scenario: str, seeds: Iterable[int], overrides: dict[str, Any] | None = None
) -> list[Episode]:
    return [play_random(scenario, int(s), overrides)[0] for s in seeds]


def play_oracle(scenario: str, seed: int, overrides: dict[str, Any] | None = None) -> Episode:
    cfg = load_config(scenario, overrides)
    oracle = Oracle(cfg, seed)
    start = time.perf_counter()
    plan = oracle.plan()
    spent = (time.perf_counter() - start) * 1e3
    if plan is None:
        return Episode(seed, Outcome.ORACLE_UNSOLVABLE, 0, 0.0, None, "oracle", 0, spent, 1)
    world = World(cfg, seed)
    play_plan(world, plan)
    return Episode(seed, world.outcome, world.t, world.hp, None, "oracle", None, spent, 1, world.killer)


def evaluate_one(task: tuple[str, str, int, dict[str, Any] | None, bool]) -> Episode:
    """방법 하나로 한 판을 돌리고 막다른 상태를 판정한다."""
    scenario, method, seed, overrides, judge = task
    if method == "oracle":
        return play_oracle(scenario, seed, overrides)
    episode, env, trace = play(scenario, method, seed, overrides)
    if judge:
        episode.dead_tick = Oracle(env.cfg, seed).first_dead_tick(trace)
    return episode


def evaluate(
    scenario: str,
    methods: Sequence[str],
    seeds: Iterable[int],
    overrides: dict[str, Any] | None = None,
    workers: int | None = None,
    judge: bool = True,
) -> list[Episode]:
    """같은 판을 모든 방법으로 돌린다. 프로세스 수는 결과에 영향을 주지 않는다."""
    seeds = tuple(int(s) for s in seeds)
    tasks = [(scenario, m, s, overrides, judge) for m in methods for s in seeds]
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    if workers == 1:
        return [evaluate_one(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(evaluate_one, tasks, chunksize=8))


def outcome_rates(episodes: list[Episode]) -> dict[Outcome, float]:
    counts = Counter(e.outcome for e in episodes)
    return {o: counts[o] / len(episodes) for o in ORDER}
