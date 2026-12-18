"""진단: Center 규칙과 Greedy, EscapeCount(k=2)를 개발 시드에서 비교한다.

평가 시드는 쓰지 않는다. 실행: python scripts/center_check.py
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from scipy.stats import binomtest

from ariadne_nav.agents.center import Center
from ariadne_nav.agents.escape_count import EscapeCount
from ariadne_nav.agents.greedy import Greedy
from ariadne_nav.config import load_config
from ariadne_nav.env.ariadne_env import AriadneEnv
from ariadne_nav.eval.seeds import check_dev_seeds

SCENARIO = "debug_chain"
SEEDS = range(3000, 3200)
MAKERS = {
    "greedy": Greedy,
    "escape_k2": lambda cfg: EscapeCount(cfg, 2),
    "center": Center,
}


def run(task: tuple[str, int]) -> tuple[str, int, str]:
    name, seed = task
    env = AriadneEnv(SCENARIO)
    obs, info = env.reset(seed=seed)
    agent = MAKERS[name](env.cfg)
    done = False
    while not done:
        obs, _, done, _, info = env.step(agent.act(obs, info))
    return name, seed, env.world.outcome.name


def main() -> None:
    check_dev_seeds(SEEDS, load_config(SCENARIO))
    tasks = [(name, seed) for name in MAKERS for seed in SEEDS]
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(run, tasks, chunksize=8))
    outcomes: dict[str, dict[int, str]] = {}
    for name, seed, outcome in results:
        outcomes.setdefault(name, {})[seed] = outcome
    for name, table in outcomes.items():
        print(name, Counter(table.values()).most_common())
    for a, b in (("escape_k2", "greedy"), ("center", "greedy"), ("escape_k2", "center")):
        wins = sum(outcomes[a][s] == "SUCCESS" != outcomes[b][s] for s in SEEDS)
        losses = sum(outcomes[b][s] == "SUCCESS" != outcomes[a][s] for s in SEEDS)
        print(f"{a} vs {b}: {wins} : {losses}, p={binomtest(wins, wins + losses, 0.5).pvalue:.3f}")


if __name__ == "__main__":
    main()
