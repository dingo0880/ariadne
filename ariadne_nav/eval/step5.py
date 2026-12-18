"""Step 5 평가. 학습한 PPO를 검증 판으로 고르고, 시험 판에서 잰다.

1. select: 중간 저장본마다 검증 판(학습 시나리오의 시드 2000000번대)에서 성공률을 잰다.
   학습 시나리오 셋의 평균 성공률이 가장 높은 저장본을 고른다. 시험 시나리오는 보지 않는다.
2. test: 고른 저장본을 여섯 시나리오의 평가 시드(900000~900199)에서 돌린다. 비교 기준 결과
   (docs/results)와 같은 판끼리 짝지어 비교한다. 판은 비교 기준 평가와 똑같이 만든다 (캐시 안 씀).

실행 (PC):
  python -m ariadne_nav.eval.step5 select --run outputs/rl/ppo_main_seed0
  python -m ariadne_nav.eval.step5 test --models outputs/rl/ppo_main_seed0/best.zip [다른 시드의 best.zip ...]

결과 이름은 "학습하지 않은 시나리오·조합에 대한 일반화"다. "영역 간 전이"라고 부르지 않는다.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from ariadne_nav.agents.oracle import Oracle
from ariadne_nav.config import load_config
from ariadne_nav.core.solver import Solver
from ariadne_nav.eval.report import by_method, method_table, paired, read_results, save_compare, wilson
from ariadne_nav.eval.runner import LABELS, Episode, play
from ariadne_nav.eval.seeds import eval_seeds
from ariadne_nav.hazards.model import HazardSpec
from ariadne_nav.rl import board_cache
from ariadne_nav.rl.settings import load_rl_config, seed_range

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "outputs" / "step5"
# 비교 기준 결과. 같은 평가 시드에서 잰 것이라 판별로 짝지을 수 있다.
BASELINES = {
    "retreat": "2026-11-05_step4_retreat_results.csv",
    "cbrn": "2026-11-06_step4_cbrn_results.csv",
    "urban": "2026-11-07_step4_urban_results.csv",
    "radiation": "2026-11-07_step4_radiation_results.csv",
    "cqb": "2026-11-07_step4_cqb_results.csv",
    "fire": "2026-11-07_step4_fire_results.csv",
}
NAMES = {
    "retreat": "후퇴/전진", "radiation": "방사능", "cqb": "CQB",
    "cbrn": "화생방", "urban": "시가전", "fire": "건물 화재",
}
PAIRS = (("ppo", "greedy"), ("ppo", "random"), ("ppo", "escape_v2_k2"), ("ppo", "escape_k2"), ("oracle", "ppo"))

_AGENT = None


def combo(spec: HazardSpec) -> tuple[str, ...]:
    """위험의 성질 조합. scripts/hazard_property_table.py의 combo와 같다."""
    return (spec.visibility.name, spec.shape.name, spec.dynamics.name, spec.damage.name, spec.onset.name)


def seen_combos(scenarios: list[str]) -> set[tuple[str, ...]]:
    seen: set[tuple[str, ...]] = set()
    for scenario in scenarios:
        seen |= {combo(HazardSpec.from_config(raw)) for raw in load_config(scenario).get("hazards") or []}
    return seen


def _init_worker(model: str) -> None:
    global _AGENT
    from ariadne_nav.rl.agent import PPOAgent

    _AGENT = PPOAgent(model)


def _dead_tick(cfg: dict[str, Any], seed: int, trace, verdict) -> int | None:
    if verdict is None:
        return Oracle(cfg, seed).first_dead_tick(trace)
    w = board_cache.ReplayWorld(cfg, seed, verdict)
    return Solver(w.board, w.zone, w.layers, w.max_ticks, w.mode, w.goal, w.graph).first_dead_tick(trace)


def _play_one(task: tuple[str, int, dict[str, Any], bool, Any, frozenset]) -> tuple[str, Episode, int]:
    """PPO로 한 판. (시나리오, 결과, 처음 보는 조합의 위험 수)."""
    scenario, seed, overrides, judge, verdict, seen = task
    factory = None
    if verdict is not None:
        factory = lambda cfg, s, hidden_seed=None: board_cache.ReplayWorld(cfg, s, verdict, hidden_seed)  # noqa: E731
    episode, env, trace = play(scenario, "ppo", seed, overrides, agent=_AGENT, world_factory=factory)
    if judge:
        episode.dead_tick = _dead_tick(env.cfg, seed, trace, verdict)
    unseen = sum(combo(layer.spec) not in seen for layer in env.world.layers)
    return scenario, episode, unseen


def run_model(model: Path, tasks: list[tuple], workers: int) -> list[tuple[str, Episode, int]]:
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(str(model),)) as pool:
        return list(pool.map(_play_one, tasks, chunksize=4))


def checkpoint_steps(path: Path) -> int:
    found = re.search(r"_(\d+)_steps", path.stem)
    return int(found.group(1)) if found else 10**12


# 1. 검증 판으로 저장본 고르기 ----------------------------------------------------------


def select(run: Path, config: str, workers: int) -> None:
    cfg = load_rl_config(config)
    scenarios = cfg["train_scenarios"]
    count = int(cfg["validation"]["seeds_per_scenario"])
    val = seed_range(cfg, "validation")
    tasks = []
    for scenario in scenarios:
        verdicts = board_cache.load(scenario)
        for seed in board_cache.usable_seeds(verdicts, val)[:count]:
            tasks.append((scenario, seed, cfg["overrides"], False, verdicts[seed], frozenset()))

    checkpoints = sorted((run / "checkpoints").glob("*.zip"), key=checkpoint_steps)
    if (run / "final.zip").exists():
        checkpoints.append(run / "final.zip")
    if not checkpoints:
        raise SystemExit(f"저장본이 없습니다: {run}")
    rows = []
    for ckpt in checkpoints:
        started = time.perf_counter()
        results = run_model(ckpt, tasks, workers)
        rates = {s: float(np.mean([e.success for name, e, _ in results if name == s])) for s in scenarios}
        rows.append({"checkpoint": ckpt.name, "steps": checkpoint_steps(ckpt), **rates, "mean": float(np.mean(list(rates.values())))})
        print(f"{ckpt.name}: " + ", ".join(f"{NAMES[s]} {r:.1%}" for s, r in rates.items()) + f" ({time.perf_counter() - started:.0f}초)", flush=True)

    with (run / "validation.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    # 평균이 같으면 먼저 나온(덜 학습한) 저장본을 고른다
    best = max(rows, key=lambda r: (r["mean"], -r["steps"]))
    shutil.copyfile(next(c for c in checkpoints if c.name == best["checkpoint"]), run / "best.zip")
    (run / "best.json").write_text(json.dumps(best, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"고른 저장본: {best['checkpoint']} (검증 판 평균 {best['mean']:.1%}) → {run / 'best.zip'}")


# 2. 시험 판 ------------------------------------------------------------------------


def write_ppo_results(rows: list[tuple[str, Episode, int]], path: Path, roles: dict[str, str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["scenario", "role", "method", "seed", "outcome", "ticks", "hp", "dead_tick", "decide_ms", "decisions", "killer", "unseen_hazards"])
        for scenario, e, unseen in sorted(rows, key=lambda r: (r[0], r[1].seed)):
            writer.writerow([scenario, roles[scenario], e.method, e.seed, e.outcome.name, e.ticks, f"{e.hp:.1f}", e.dead_tick, f"{e.decide_ms:.3f}", e.decisions, e.killer, unseen])


def scenario_lines(scenario: str, role: str, ppo: list[Episode], unseen: list[int], out: Path) -> tuple[list[str], dict[str, Any]]:
    baseline = read_results(ROOT / "docs" / "results" / BASELINES[scenario])
    episodes = baseline + ppo
    groups = by_method(episodes)
    save_compare(episodes, out / f"{scenario}_compare.png", f"{NAMES[scenario]} ({role}): 시험 판 {len(ppo)}개")
    lines = [f"## {NAMES[scenario]} ({role})", "", *method_table(episodes), ""]
    lines += ["| 비교 | 앞쪽이 나은 판 | 뒤쪽이 나은 판 | 차이 (95% 구간) | p |", "|---|---|---|---|---|"]
    wins = sum(e.success for e in ppo)
    summary: dict[str, Any] = {"scenario": scenario, "role": role, "ppo": wins / len(ppo), "wins": wins, "n": len(ppo)}
    for first, second in PAIRS:
        if first not in groups or second not in groups:
            continue
        result = paired(groups[first], groups[second])
        low, high = result.interval
        lines.append(f"| {LABELS[first]} vs {LABELS[second]} | {result.wins} | {result.losses} | {result.difference:+.1%} ({low:+.1%}~{high:+.1%}) | {result.p_value:.3f} |")
        if (first, second) == ("ppo", "greedy"):
            summary.update(greedy=float(np.mean([e.success for e in groups["greedy"]])), diff=result.difference, p=result.p_value)
    result = paired(groups["ppo"], groups["greedy"], key=lambda e: not e.dead_end)
    lines.append(f"| PPO vs Greedy (막다른 상태 회피) | {result.wins} | {result.losses} | {result.difference:+.1%} | {result.p_value:.3f} |")
    lines += ["", f"처음 보는 성질 조합의 위험이 있는 판: {sum(u > 0 for u in unseen)}개 / {len(unseen)}개", ""]
    return lines, summary


def test(models: list[Path], config: str, workers: int, out: Path) -> None:
    cfg = load_rl_config(config)
    train, tests = cfg["train_scenarios"], cfg["test_scenarios"]
    # 비교 기준 결과가 없으면 오래 걸리는 평가를 시작하기 전에 멈춘다.
    missing = [ROOT / "docs" / "results" / BASELINES[s] for s in train + tests
               if not (ROOT / "docs" / "results" / BASELINES[s]).is_file()]
    if missing:
        raise FileNotFoundError("비교 기준 CSV가 없습니다. 평가 전에 준비하세요:\n" + "\n".join(map(str, missing)))
    roles = {**{s: "학습 시나리오" for s in train}, **{s: "시험 시나리오" for s in tests}}
    seen = frozenset(seen_combos(train))
    tasks = [
        (scenario, seed, cfg["overrides"], True, None, seen)
        for scenario in train + tests
        for seed in eval_seeds(load_config(scenario))
    ]
    text = ["# Step 5 결과: 학습하지 않은 시나리오·조합에 대한 일반화", ""]
    for model in models:
        name = model.parent.name
        target = out / name
        target.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        rows = run_model(model, tasks, workers)
        write_ppo_results(rows, target / "ppo_results.csv", roles)
        text += [f"# 학습 {name} ({model.name}, 평가 {time.perf_counter() - started:.0f}초)", ""]
        best = model.parent / "best.json"
        val = json.loads(best.read_text(encoding="utf-8"))["mean"] if best.exists() else None
        summaries = []
        for scenario in train + tests:
            mine = [(e, u) for s, e, u in rows if s == scenario]
            lines, summary = scenario_lines(scenario, roles[scenario], [e for e, _ in mine], [u for _, u in mine], target)
            text += lines
            summaries.append(summary)
        text += ["## 요약", "", "| 시나리오 | 역할 | PPO | Greedy | 차이 | p |", "|---|---|---|---|---|---|"]
        for s in summaries:
            low, high = wilson(s["wins"], s["n"])
            text.append(f"| {NAMES[s['scenario']]} | {s['role']} | {s['ppo']:.1%} ({low:.1%}~{high:.1%}) | {s.get('greedy', float('nan')):.1%} | {s.get('diff', float('nan')):+.1%} | {s.get('p', float('nan')):.3f} |")
        if val is not None:
            test_mean = float(np.mean([s["ppo"] for s in summaries if s["role"] == "시험 시나리오"]))
            text += ["", f"검증 판 평균 {val:.1%} → 시험 시나리오 평균 {test_mean:.1%} (떨어진 정도 {val - test_mean:+.1%}p)", ""]
        (out / "summary.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))
    print(f"결과 저장: {out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("select", "test"))
    parser.add_argument("--config", default="ppo_main")
    parser.add_argument("--run", type=Path, help="select: 학습 결과 폴더")
    parser.add_argument("--models", type=Path, nargs="+", help="test: 고른 저장본들 (학습 시드마다 하나)")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    workers = args.workers or max(1, (os.cpu_count() or 2) - 1)
    if args.command == "select":
        if args.run is None:
            parser.error("select에는 --run이 필요합니다")
        select(args.run, args.config, workers)
    else:
        if not args.models:
            parser.error("test에는 --models가 필요합니다")
        test(args.models, args.config, workers, args.out)


if __name__ == "__main__":
    main()
