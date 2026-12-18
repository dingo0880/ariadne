"""틱당 걸리는 시간을 잰다.

실행: python -m ariadne_nav.eval.bench --size 256
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from ariadne_nav.agents.random_agent import RandomAgent
from ariadne_nav.config import load_config
from ariadne_nav.core.world import World
from ariadne_nav.env.ariadne_env import AriadneEnv


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", default="step1_demo")
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--ticks", type=int, default=100)
    args = parser.parse_args()

    # 판을 크게 해도 위험이 일찍 끝나지 않도록 체력을 넉넉히 둔다
    overrides = {"board": {"size": args.size}, "agent": {"max_hp": 1e9}, "max_ticks": 10_000}
    overrides["zone"] = {"wait_ticks": 5_000, "outside_damage": [0.0, 0.0, 0.0]}
    overrides["hazards"] = [
        {**h, "damage_per_tick": 0.0} if h["shape"] == "FIELD" else {**h, "count_per_km2": 0.0}
        for h in load_config(args.scenario)["hazards"]
    ]

    start = time.perf_counter()
    world = World(load_config(args.scenario, overrides), args.seed)
    build_s = time.perf_counter() - start

    start = time.perf_counter()
    for _ in range(args.ticks):
        world.tick()
    tick_ms = (time.perf_counter() - start) / args.ticks * 1e3

    env = AriadneEnv(args.scenario, overrides)
    obs, info = env.reset(seed=args.seed)
    agent = RandomAgent(np.random.default_rng(args.seed))
    start_tick = env.world.t
    start = time.perf_counter()
    decisions = 0
    while env.world.t - start_tick < args.ticks:
        obs, _, done, _, info = env.step(agent.act(obs, info))
        decisions += 1
        if done:
            break
    elapsed = time.perf_counter() - start
    ticks = max(1, env.world.t - start_tick)

    print(f"판 {args.size}×{args.size}, 시드 {args.seed}")
    print(f"판 만들기      {build_s * 1e3:8.1f} ms")
    print(f"틱만           {tick_ms:8.2f} ms/틱")
    print(f"판단 포함      {elapsed / ticks * 1e3:8.2f} ms/틱 ({decisions}번 판단, {ticks}틱)")


if __name__ == "__main__":
    main()
