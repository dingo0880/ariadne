"""고정 EscapeCount v4와 후속 탐색을 줄인 버전을 동일 상태에서 비교한다."""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean, median
from time import perf_counter_ns

import numpy as np

from ariadne_nav.agents.escape_count_v4 import EscapeCountV4
from ariadne_nav.env.ariadne_env import AriadneEnv
from ariadne_nav.rl.run_artifacts import create_run_directory, write_json_atomic
from escape_count_v4_fast import EscapeCountV4Fast

SCENARIOS = ("fire", "radiation")
SEEDS = range(8, 24)


def _run_board(task):
    scenario, seed = task
    env = AriadneEnv(scenario)
    share = float(env.cfg["escape"]["forward_share"])
    agents = (EscapeCountV4(env.cfg, share), EscapeCountV4Fast(env.cfg, share))
    times = []
    try:
        obs, info = env.reset(seed=seed)
        done = False
        while not done:
            actions, elapsed = [None, None], [0, 0]
            # CPU 캐시의 순서 효과를 양쪽에 나눠 준다.
            for index in (0, 1) if (seed + len(times)) % 2 == 0 else (1, 0):
                start = perf_counter_ns()
                actions[index] = agents[index].act(obs, info)
                elapsed[index] = perf_counter_ns() - start
            if actions[0] != actions[1]:
                raise AssertionError(
                    f"{scenario}/{seed} tick={info['t']} decision={len(times)}: "
                    f"original={actions[0]} fast={actions[1]}"
                )
            times.append((info["t"], actions[0], actions[1], *elapsed))
            obs, _, done, _, info = env.step(actions[1])
        final = (env.world.outcome.name, env.world.t, env.world.hp, tuple(env.world.trail))
        if seed in SEEDS[:2]:
            _verify_independent_replay(env, seed, agents[0], times, final)
        return seed, final[:3], times
    finally:
        env.close()


def _verify_independent_replay(env, seed, agent, reference, expected):
    obs, info = env.reset(seed=seed)
    done, i = False, 0
    while not done:
        action = agent.act(obs, info)
        if i >= len(reference) or (info["t"], action) != tuple(reference[i][:2]):
            raise AssertionError(f"독립 재생의 판단이 다릅니다: seed={seed}, tick={info['t']}")
        obs, _, done, _, info = env.step(action)
        i += 1
    final = (env.world.outcome.name, env.world.t, env.world.hp, tuple(env.world.trail))
    if i != len(reference) or final != expected:
        raise AssertionError(f"독립 재생의 경로 또는 종료 상태가 다릅니다: seed={seed}")


def run(scenario, name, workers):
    root = Path(__file__).resolve().parent / "results"
    out = create_run_directory(root, name)
    status = {"scenario": scenario, "seeds": list(SEEDS), "workers": workers}
    write_json_atomic(out / "run.json", {**status, "status": "running"})
    tasks = [(scenario, s) for s in SEEDS]
    pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    clock = [[], []]
    wins = 0
    try:
        results = map(_run_board, tasks) if pool is None else pool.map(_run_board, tasks)
        with (
            (out / "episodes.csv").open("x", newline="", encoding="utf-8") as episode_file,
            (out / "decisions.csv").open("x", newline="", encoding="utf-8") as decision_file,
        ):
            episodes = csv.writer(episode_file)
            decisions = csv.writer(decision_file)
            episodes.writerow(["seed", "outcome", "ticks", "hp", "decisions", "independent_replay"])
            decisions.writerow(["seed", "tick", "v4_action", "fast_action", "v4_ns", "fast_ns"])
            for i, (seed, final, rows) in enumerate(results, 1):
                wins += final[0] == "SUCCESS"
                episodes.writerow([seed, *final, len(rows), seed in SEEDS[:2]])
                decisions.writerows((seed, *row) for row in rows)
                for row in rows:
                    clock[0].append(row[-2] / 1e6)
                    clock[1].append(row[-1] / 1e6)
                if i % 4 == 0:
                    print(f"{scenario}: {i}/{len(SEEDS)}", flush=True)
        mean_original, mean_fast = map(mean, clock)
        write_json_atomic(out / "summary.json", {
            **status, "episodes": len(SEEDS), "success_each": wins, "decisions_matched": len(clock[0]),
            "independent_replays_matched": list(SEEDS[:2]),
            "v4_mean_ms": mean_original, "fast_mean_ms": mean_fast,
            "v4_median_ms": median(clock[0]), "fast_median_ms": median(clock[1]),
            "v4_p95_ms": float(np.percentile(clock[0], 95)),
            "fast_p95_ms": float(np.percentile(clock[1], 95)),
            "mean_time_reduction": 1 - mean_fast / mean_original,
        })
    except BaseException:
        write_json_atomic(out / "run.json", {**status, "status": "failed"})
        raise
    finally:
        if pool is not None:
            pool.shutdown(cancel_futures=True)
    write_json_atomic(out / "run.json", {**status, "status": "complete"})
    print(out / "summary.json", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=SCENARIOS, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers는 양수여야 합니다")
    run(args.scenario, args.name, args.workers)


if __name__ == "__main__":
    main()
