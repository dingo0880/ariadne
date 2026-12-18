"""Step 1 확인용 그림을 만든다.

실행: python -m ariadne_nav.viz.demo --size 64 --seed 1
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ariadne_nav.agents.random_agent import RandomAgent
from ariadne_nav.env.ariadne_env import AriadneEnv
from ariadne_nav.viz.render import save_obs_debug, save_view

OUTPUT = Path(__file__).resolve().parents[2] / "outputs" / "step1"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", default="step1_demo")
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--ticks", type=int, default=40)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    env = AriadneEnv(args.scenario, {"board": {"size": args.size}})
    obs, info = env.reset(seed=args.seed)
    agent = RandomAgent(np.random.default_rng(args.seed))
    done = False
    while not done and env.world.t < args.ticks:
        obs, _, done, _, info = env.step(agent.act(obs, info))

    tag = f"size{args.size}_seed{args.seed}"
    for view in ("terrain", "oracle", "agent"):
        save_view(env.world, view, args.out / f"{view}_{tag}.png")
    save_obs_debug(obs, args.out / f"obs_debug_{tag}.png")
    print(f"{env.world.t}틱, 결과: {env.world.outcome.value}, 체력 {env.world.hp:.0f}")
    print(f"그림 저장: {args.out}")


if __name__ == "__main__":
    main()
