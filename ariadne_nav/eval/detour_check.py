"""목표형 판의 고를 길 검사. 신의 길을 막고 다시 찾는다."""

from __future__ import annotations

import csv
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ariadne_nav.agents.oracle import Oracle
from ariadne_nav.config import load_config


def check_seed(task: tuple[str, int]) -> tuple[int, bool]:
    scenario, seed = task
    oracle = Oracle(load_config(scenario), seed)
    plan = oracle.plan()
    if plan is None:
        return seed, False
    return seed, oracle.has_detour(oracle.start, plan)


def check_stairs(task: tuple[str, int]) -> tuple[int, bool | None]:
    scenario, seed = task
    oracle = Oracle(load_config(scenario), seed)
    plan = oracle.plan()
    if plan is None:
        return seed, False
    return seed, oracle.has_stair_detour(oracle.start, plan, oracle.world_board)


def run_stair_check(scenario: str, seeds, workers: int | None = None) -> dict[int, bool | None]:
    tasks = [(scenario, int(s)) for s in seeds]
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    if workers == 1:
        return dict(check_stairs(t) for t in tasks)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return dict(pool.map(check_stairs, tasks, chunksize=4))


def run_detour_check(scenario: str, seeds, workers: int | None = None) -> dict[int, bool]:
    tasks = [(scenario, int(s)) for s in seeds]
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    if workers == 1:
        return dict(check_seed(t) for t in tasks)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return dict(pool.map(check_seed, tasks, chunksize=4))


def write_detour_cache(results: dict[int, bool], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "detour"])
        for seed, value in sorted(results.items()):
            writer.writerow([seed, value])
