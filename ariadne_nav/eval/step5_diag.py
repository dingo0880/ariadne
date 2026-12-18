"""Step 5 진단. 학습한 PPO의 성공률이 왜 오르지 않았는지 검증 판에서 본다.

학습 시나리오(후퇴/전진·방사능·CQB)의 검증 판(시드 2000000번대) 각 100개, 300개만 쓴다.
시험 시나리오와 평가 시드는 쓰지 않는다. 숨은 정보(신의 탐색)는 사후 분석에만 쓰고 정책 입력에는 넣지 않는다.
판은 학습 판 캐시의 출발지 판정으로 재생하고(`ReplayWorld`), 모든 방법이 같은 환경 설정·후보 규칙·행동 마스크를 쓴다.

실행 (PC, 순서대로):
  python -m ariadne_nav.eval.step5_diag checkpoints --run outputs/rl/ppo_main_seed0   # 저장본 전부 결정적 평가, 최적 고르기
  python -m ariadne_nav.eval.step5_diag compare --run outputs/rl/ppo_main_seed0       # 기준 방법, 재현한 미학습 모델, 확률대로 고르는 평가
  python -m ariadne_nav.eval.step5_diag trace --run outputs/rl/ppo_main_seed0         # 최적 저장본의 판단 기록, 실패 분석
  python -m ariadne_nav.eval.step5_diag report --run outputs/rl/ppo_main_seed0        # 표와 그림

경로 위험 실험 (11/11, CLAUDE.md 13장의 성공 기준):
  python -m ariadne_nav.eval.step5_diag checkpoints --run outputs/rl/ppo_path_risk_seed0 --config ppo_path_risk  # 검증 판으로 저장본 고르기
  python -m ariadne_nav.eval.step5_diag criteria --run outputs/rl/ppo_path_risk_seed0 --config ppo_path_risk     # 비교 전용 판(2000100번대)에서 기준 1~3
  기존 학습(--old-run, 기본 ppo_main_seed0)의 고른 저장본은 그 모델이 배운 관측 설정(--old-config)으로 돌린다.

결과: outputs/step5_diag/<학습 이름>/. 원래 저장본은 읽기만 한다.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from ariadne_nav.agents.greedy import Greedy
from ariadne_nav.core.pathing import plan_path
from ariadne_nav.core.solver import Solver, State
from ariadne_nav.env.ariadne_env import AriadneEnv
from ariadne_nav.eval.report import Paired, wilson
from ariadne_nav.eval.runner import play
from ariadne_nav.hazards.layers import FieldLayer
from ariadne_nav.hazards.model import Damage
from ariadne_nav.rl import board_cache
from ariadne_nav.rl.settings import load_rl_config, seed_range

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "outputs" / "step5_diag"
NAMES = {"retreat": "후퇴/전진", "radiation": "방사능", "cqb": "CQB"}
SCENARIO_ORDER = {"retreat": 0, "radiation": 1, "cqb": 2}
WINDOW = 5  # 막다른 상태(또는 사망) 직전에 살펴볼 판단 수
SAMPLE_SEED = 20261110  # 실패한 판을 표본으로 고를 때 쓰는 난수 시드
OUT_ROOT = OUTPUT
_AGENT: Any = None


# 공통 ---------------------------------------------------------------------------


def boards(cfg: dict[str, Any], limit: int | None = None, role: str = "validation") -> list[tuple[str, int, board_cache.Verdict]]:
    """학습 시나리오의 검증 판(role=validation) 또는 비교 전용 검증 판(role=compare).
    오래 걸리는 시나리오를 먼저 둔다 (프로세스 사이 일을 고르게)."""
    if role not in ("validation", "compare"):
        raise ValueError(f"검증 판 종류가 아닙니다: {role}")
    span = seed_range(cfg, role)
    count = int(cfg["validation"]["seeds_per_scenario"]) if role == "validation" else len(span)
    out = []
    for scenario in cfg["train_scenarios"]:
        verdicts = board_cache.load(scenario)
        seeds = board_cache.usable_seeds(verdicts, span)[:count]
        if limit is not None:
            seeds = seeds[:limit]
        out += [(scenario, seed, verdicts[seed]) for seed in seeds]
    for scenario, seed, _ in out:
        if scenario not in cfg["train_scenarios"] or seed not in span:
            raise ValueError(f"{role} 판이 아닙니다: {scenario}/{seed}")
    return sorted(out, key=lambda x: (SCENARIO_ORDER.get(x[0], 9), x[1]))


def _factory(verdict: board_cache.Verdict):
    return lambda cfg, s, hidden_seed=None: board_cache.ReplayWorld(cfg, s, verdict, hidden_seed)


def _dose_hook(store: dict[str, float]):
    """틱마다 누적 피해를 위험별로 더한다. 피해를 준 틱과 같은 위험 상태를 본다 (tick 안에서 퍼짐 → 이동 → 피해 순)."""

    def hook(world) -> None:
        for layer in world.layers:
            if isinstance(layer, FieldLayer) and layer.spec.damage is Damage.CUMULATIVE:
                dose = float(layer.concentration(world.pos)) * float(layer.spec.damage_per_tick)
                if dose > 0.0:
                    store[layer.spec.name] = store.get(layer.spec.name, 0.0) + dose

    return hook


class SampledPPO:
    """학습 때처럼 정책 확률대로 뽑는다. 판마다 torch 난수를 고정해 다시 돌려도 같게 한다."""

    def __init__(self, agent):
        self.agent = agent
        self.model = agent.model

    def begin(self, key: int) -> None:
        import torch

        torch.manual_seed(key)

    def act(self, obs, info) -> int:
        action, _ = self.model.predict(obs, action_masks=info["action_mask"], deterministic=False)
        return int(action)


def _sample_key(scenario: str, seed: int) -> int:
    return (SCENARIO_ORDER[scenario] + 1) * 100_000_000 + seed


def _init_worker(model: str | None, sampled: bool) -> None:
    global _AGENT
    if model is None:
        _AGENT = None
        return
    from ariadne_nav.rl.agent import PPOAgent

    agent = PPOAgent(model)
    _AGENT = SampledPPO(agent) if sampled else agent


def _cause(outcome: str, killer: str, dose_top: str) -> str:
    if outcome == "SUCCESS":
        return ""
    if outcome == "DEAD_HAZARD":
        return f"누적 피해({dose_top or '?'})"
    if outcome in ("DEAD_INSTANT", "DEAD_LETHAL"):
        return f"{killer or '?'}"
    return {"TIMEOUT": "시간 초과"}.get(outcome, outcome)


def _episode(task: tuple) -> dict[str, Any]:
    method, scenario, seed, verdict, overrides = task
    store: dict[str, float] = {}
    agent = None
    if method.startswith("ppo"):
        agent = _AGENT
        if hasattr(agent, "begin"):
            agent.begin(_sample_key(scenario, seed))
    started = time.perf_counter()
    episode, env, _ = play(
        scenario, "ppo" if agent is not None else method, seed, overrides,
        on_tick=_dose_hook(store), agent=agent, world_factory=_factory(verdict),
    )
    dose_top = max(store, key=store.get) if store else ""
    outcome = episode.outcome.name
    return {
        "method": method, "scenario": scenario, "seed": seed, "outcome": outcome,
        "cause": _cause(outcome, episode.killer or "", dose_top), "ticks": episode.ticks, "hp": round(episode.hp, 2),
        "decisions": episode.decisions, "killer": episode.killer or "", "dose_top": dose_top,
        "dose": json.dumps({k: round(v, 2) for k, v in store.items()}), "seconds": round(time.perf_counter() - started, 2),
    }


def run_pool(tasks: list[tuple], fn, model: Path | None, workers: int, sampled: bool = False) -> list:
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(str(model) if model else None, sampled)) as pool:
        return list(pool.map(fn, tasks, chunksize=1))


def write_rows(path: Path, rows: list[dict[str, Any]], append: bool = False) -> None:
    if not rows:
        return
    new = not (append and path.exists())
    if new:
        fields = list(dict.fromkeys(k for row in rows for k in row))
    else:
        # 이어 쓸 때는 파일 머리줄의 열 순서를 따른다 (줄마다 열이 다르면 값이 밀리지 않게)
        with path.open(newline="", encoding="utf-8") as f:
            fields = next(csv.reader(f))
    with path.open("a" if append else "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, restval="")
        if new:
            writer.writeheader()
        writer.writerows(rows)


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def checkpoint_list(run: Path) -> list[tuple[str, int, Path]]:
    """(이름, 학습 판단 수, 경로). final은 run.json의 실제 판단 수를 쓴다."""
    items = []
    for path in (run / "checkpoints").glob("ppo_*_steps.zip"):
        items.append((path.stem, int(path.stem.split("_")[1]), path))
    items.sort(key=lambda x: x[1])
    if (run / "final.zip").exists():
        done = json.loads((run / "run.json").read_text(encoding="utf-8")).get("done_steps")
        items.append(("final", int(done), run / "final.zip"))
    return items


def out_dir(run: Path) -> Path:
    path = OUT_ROOT / run.name
    path.mkdir(parents=True, exist_ok=True)
    return path


def success_map(rows: list[dict[str, str]], method: str) -> dict[tuple[str, int], bool]:
    return {(r["scenario"], int(r["seed"])): r["outcome"] == "SUCCESS" for r in rows if r["method"] == method}


def pair(a: dict, b: dict) -> Paired:
    if set(a) != set(b):
        raise ValueError("두 방법의 판이 다릅니다")
    wins = sum(a[k] and not b[k] for k in a)
    losses = sum(b[k] and not a[k] for k in a)
    return Paired(wins, losses, len(a))


# 1. 저장본 고르기 -------------------------------------------------------------------


def cmd_checkpoints(run: Path, config: str, workers: int, limit: int | None) -> None:
    cfg = load_rl_config(config)
    out = out_dir(run)
    tasks_base = boards(cfg, limit)
    path = out / "checkpoint_episodes.csv"
    done = Counter(r["method"] for r in read_rows(path))
    for name, steps, ckpt in checkpoint_list(run):
        method = f"ppo@{name}"
        if done.get(method, 0) == len(tasks_base):
            continue
        started = time.perf_counter()
        rows = run_pool([(method, s, seed, v, cfg["overrides"]) for s, seed, v in tasks_base], _episode, ckpt, workers)
        for row in rows:
            row["steps"] = steps
        write_rows(path, rows, append=True)
        rates = {s: np.mean([r["outcome"] == "SUCCESS" for r in rows if r["scenario"] == s]) for s in cfg["train_scenarios"]}
        print(f"{name} ({steps:,}): " + ", ".join(f"{NAMES[s]} {v:.1%}" for s, v in rates.items())
              + f" ({time.perf_counter() - started:.0f}초)", flush=True)

    rows = read_rows(path)
    table = []
    for name, steps, ckpt in checkpoint_list(run):
        mine = [r for r in rows if r["method"] == f"ppo@{name}"]
        rates = {s: float(np.mean([r["outcome"] == "SUCCESS" for r in mine if r["scenario"] == s])) for s in cfg["train_scenarios"]}
        table.append({"checkpoint": name, "steps": steps, "path": str(ckpt), **rates, "mean": float(np.mean(list(rates.values())))})
    write_rows(out / "validation_checkpoints.csv", table)
    # step5.select와 같은 기준: 시나리오별 성공률의 평균이 가장 높은 것, 같으면 덜 학습한 것
    best = max(table, key=lambda r: (r["mean"], -r["steps"]))
    best.update(
        criterion="학습 시나리오 3개의 검증 판 성공률 평균이 가장 높은 저장본. 같으면 학습 판단 수가 적은 것 (eval/step5.py select와 같은 기준)",
        boards=f"시나리오마다 검증 시드 {len(tasks_base) // len(cfg['train_scenarios'])}개 (2000000번대), 결정적 평가",
        note="이 판들로 고른 저장본이라 같은 판에서 잰 비교는 탐색 결과다. 원래 저장본은 복사·수정하지 않았다.",
    )
    (out / "best.json").write_text(json.dumps(best, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"고른 저장본: {best['checkpoint']} ({best['steps']:,} 판단, 평균 {best['mean']:.1%}) {best['path']}")


# 2. 기준 방법, 미학습 모델, 확률 평가 ------------------------------------------------------


def make_untrained(run: Path, config: str, out: Path) -> Path:
    """학습 코드와 같은 설정·시드로 새 모델을 만든다. 원래 학습의 초기 모델과 같다는 보장은 없다 (원래는 CUDA)."""
    path = out / "untrained_reproduced.zip"
    if path.exists():
        return path
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.vec_env import DummyVecEnv

    from ariadne_nav.rl.mixed_env import MixedScenarioEnv
    from ariadne_nav.rl.policy import CandidatePolicy

    cfg = load_rl_config(config)
    info = json.loads((run / "run.json").read_text(encoding="utf-8"))
    val = seed_range(cfg, "validation")
    verdicts = {s: board_cache.load(s) for s in cfg["train_scenarios"]}
    seeds = {s: board_cache.usable_seeds(verdicts[s], val) for s in cfg["train_scenarios"]}
    vec = DummyVecEnv([lambda: MixedScenarioEnv(cfg["train_scenarios"], seeds, cfg.get("overrides"), verdicts)])
    model = MaskablePPO(
        CandidatePolicy, vec, policy_kwargs={"network": cfg["network"]}, seed=int(info["run_seed"]),
        device="cpu", verbose=0, **cfg["ppo"],
    )
    model.save(str(path))
    vec.close()
    (out / "untrained_reproduced.json").write_text(json.dumps({
        "note": "원래 학습의 초기 모델은 저장되지 않았다. 이 모델은 학습 코드와 같은 설정·학습 시드로 CPU에서 새로 만든 것이라 "
                "원래 초기 모델과 같다는 보장이 없다 (원래 학습은 CUDA). 학습하지 않은 정책의 참고값으로만 쓴다.",
        "run_seed": info["run_seed"],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def cmd_compare(run: Path, config: str, workers: int, limit: int | None) -> None:
    cfg = load_rl_config(config)
    out = out_dir(run)
    tasks_base = boards(cfg, limit)
    best = json.loads((out / "best.json").read_text(encoding="utf-8"))
    ckpts = {name: (steps, path) for name, steps, path in checkpoint_list(run)}
    half = min(ckpts, key=lambda n: abs(ckpts[n][0] - 500_000))
    untrained = make_untrained(run, config, out)
    jobs: list[tuple[str, Path | None, bool]] = [
        ("random", None, False), ("greedy", None, False), ("escape_v2_k2", None, False),
        ("ppo_untrained_det", untrained, False), ("ppo_untrained_sample", untrained, True),
        (f"ppo@{half}_sample", ckpts[half][1], True),
        ("ppo@final_sample", ckpts["final"][1], True),
        (f"ppo@{best['checkpoint']}_sample", Path(best["path"]), True),
    ]
    path = out / "compare_episodes.csv"
    done = Counter(r["method"] for r in read_rows(path))
    for method, model, sampled in dict.fromkeys(jobs):
        if done.get(method, 0) == len(tasks_base):
            continue
        started = time.perf_counter()
        rows = run_pool([(method, s, seed, v, cfg["overrides"]) for s, seed, v in tasks_base], _episode, model, workers, sampled)
        write_rows(path, rows, append=True)
        rates = {s: np.mean([r["outcome"] == "SUCCESS" for r in rows if r["scenario"] == s]) for s in cfg["train_scenarios"]}
        print(f"{method}: " + ", ".join(f"{NAMES[s]} {v:.1%}" for s, v in rates.items()) + f" ({time.perf_counter() - started:.0f}초)", flush=True)


# 2b. 성공 기준 판정 (11/10 학습 전에 정함, CLAUDE.md 13장 "Step 5 경로 위험 특징 실험") ----------------


def judge(no: str, text: str, first: str, second: str, succ: dict[str, dict], scenarios: list[str]) -> dict[str, Any]:
    """같은 판끼리 짝지은 비교. 차이의 95% 구간 하한이 0보다 크면 기준을 통과한다."""
    a, b = succ[first], succ[second]
    p = pair(a, b)
    lo, hi = p.interval
    per = {}
    for s in scenarios:
        ps = pair({k: v for k, v in a.items() if k[0] == s}, {k: v for k, v in b.items() if k[0] == s})
        slo, shi = ps.interval
        per[s] = {"first_rate": float(np.mean([v for k, v in a.items() if k[0] == s])),
                  "second_rate": float(np.mean([v for k, v in b.items() if k[0] == s])),
                  "wins": ps.wins, "losses": ps.losses, "total": ps.total, "difference": ps.difference,
                  "ci_low": slo, "ci_high": shi, "p": ps.p_value}
    return {
        "no": no, "text": text, "first": first, "second": second,
        "first_rate": float(np.mean(list(a.values()))), "second_rate": float(np.mean(list(b.values()))),
        "wins": p.wins, "losses": p.losses, "total": p.total, "difference": p.difference,
        "ci_low": lo, "ci_high": hi, "p": p.p_value, "passed": bool(lo > 0), "per_scenario": per,
    }


def cmd_criteria(run: Path, config: str, workers: int, limit: int | None, old_run: Path, old_config: str) -> None:
    """비교 전용 검증 판에서 성공 기준 1~3과 함께 보고할 비교를 잰다. 저장본은 cmd_checkpoints가 검증 판으로 고른 것을 쓴다."""
    cfg, old_cfg = load_rl_config(config), load_rl_config(old_config)
    out = out_dir(run)
    tasks_base = boards(cfg, limit, role="compare")
    val = seed_range(cfg, "validation")
    if any(seed in val for _, seed, _ in tasks_base):
        raise ValueError("비교 판에 저장본을 고른 검증 판이 섞였습니다")
    if seed_range(old_cfg, "compare") != seed_range(cfg, "compare") or old_cfg["train_scenarios"] != cfg["train_scenarios"]:
        raise ValueError("두 설정의 비교 전용 판이 다릅니다")
    best = json.loads((out / "best.json").read_text(encoding="utf-8"))
    old_best = json.loads((OUT_ROOT / old_run.name / "best.json").read_text(encoding="utf-8"))
    new_o, old_o = cfg["overrides"], old_cfg["overrides"]  # 모델마다 학습 때의 관측 설정으로 돌린다
    b, ob = best["checkpoint"], old_best["checkpoint"]
    new_det, new_sample = f"ppo_new@{b}_det", f"ppo_new@{b}_sample"
    old_det, old_sample = f"ppo_old@{ob}_det", f"ppo_old@{ob}_sample"
    jobs: list[tuple[str, Path | None, bool, dict]] = [
        # 판정에 쓰는 것을 먼저 돌린다
        (new_det, Path(best["path"]), False, new_o), ("greedy", None, False, new_o),
        (new_sample, Path(best["path"]), True, new_o), ("ppo_new@initial_sample", run / "initial.zip", True, new_o),
        (old_det, Path(old_best["path"]), False, old_o),
        # 함께 보고 (판정에 쓰지 않음)
        ("random", None, False, new_o), ("escape_v2_k2", None, False, new_o),
        ("ppo_new@final_det", run / "final.zip", False, new_o), ("ppo_new@final_sample", run / "final.zip", True, new_o),
        ("ppo_new@initial_det", run / "initial.zip", False, new_o), (old_sample, Path(old_best["path"]), True, old_o),
    ]
    path = out / "criteria_episodes.csv"
    done = Counter(r["method"] for r in read_rows(path))
    seen: set[str] = set()
    for method, model, sampled, overrides in jobs:
        if method in seen:
            continue
        seen.add(method)
        if done.get(method, 0) == len(tasks_base):
            continue
        if model is not None and not model.exists():
            raise FileNotFoundError(model)
        started = time.perf_counter()
        rows = run_pool([(method, s, seed, v, overrides) for s, seed, v in tasks_base], _episode, model, workers, sampled)
        for row in rows:
            row["model"] = str(model) if model else ""
            row["boards"] = "compare"
        write_rows(path, rows, append=True)
        rates = {s: np.mean([r["outcome"] == "SUCCESS" for r in rows if r["scenario"] == s]) for s in cfg["train_scenarios"]}
        print(f"{method}: " + ", ".join(f"{NAMES[s]} {v:.1%}" for s, v in rates.items()) + f" ({time.perf_counter() - started:.0f}초)", flush=True)

    rows = read_rows(path)
    succ = {m: success_map(rows, m) for m in seen}
    scen = cfg["train_scenarios"]
    criteria = [
        judge("1", "결정적: 새 PPO(고른 저장본) 대 Greedy", new_det, "greedy", succ, scen),
        judge("2", "확률대로: 새 PPO(고른 저장본) 대 이 학습의 initial.zip", new_sample, "ppo_new@initial_sample", succ, scen),
        judge("3", f"결정적: 새 PPO(고른 저장본) 대 기존 ppo_main 시드 0의 고른 저장본({ob})", new_det, old_det, succ, scen),
    ]
    extra = [
        judge("-", "결정적: 새 PPO(고른 저장본) 대 Random", new_det, "random", succ, scen),
        judge("-", "결정적: 새 PPO(고른 저장본) 대 EscapeCount v2 k=2", new_det, "escape_v2_k2", succ, scen),
        judge("-", "결정적: 새 PPO(최종) 대 Greedy", "ppo_new@final_det", "greedy", succ, scen),
        judge("-", "확률대로: 새 PPO(최종) 대 initial.zip", "ppo_new@final_sample", "ppo_new@initial_sample", succ, scen),
        judge("-", "확률대로: 새 PPO(고른 저장본) 대 기존 PPO(고른 저장본)", new_sample, old_sample, succ, scen),
        judge("-", "결정적: 기존 PPO(고른 저장본) 대 Greedy", old_det, "greedy", succ, scen),
    ]
    rates = {}
    for m in sorted(seen, key=lambda x: [j[0] for j in jobs].index(x)):
        vals = succ[m]
        k, n = sum(vals.values()), len(vals)
        rates[m] = {"rate": k / n, "ci": wilson(k, n), "n": n,
                    **{s: float(np.mean([v for key, v in vals.items() if key[0] == s])) for s in scen}}
    span = seed_range(cfg, "compare")
    result = {
        "boards": f"비교 전용 검증 판, 시나리오마다 {len(tasks_base) // len(scen)}개 (시드 {span.start}~{span.stop - 1}), 판 {len(tasks_base)}개",
        "new_checkpoint": best, "old_checkpoint": old_best, "rates": rates,
        "criteria": criteria, "extra": extra,
        "note": "판정은 학습 전에 정한 기준 1~3만 쓴다. 학습 시드 하나의 결과다. 저장본은 다른 판(검증 판 2000000~2000099)으로 골랐다.",
    }
    (out / "criteria.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    for c in criteria:
        lo, hi = c["ci_low"], c["ci_high"]
        print(f"기준 {c['no']} {'통과' if c['passed'] else '통과 못 함'}: {c['text']} "
              f"{c['first_rate']:.1%} 대 {c['second_rate']:.1%}, 차이 {c['difference']:+.1%} [{lo:+.1%}, {hi:+.1%}], "
              f"{c['wins']}:{c['losses']}, p={c['p']:.3g}")


# 3. 판단 기록과 실패 분석 --------------------------------------------------------------


def _policy_probs(model, obs, mask) -> np.ndarray:
    import torch

    obs_t, _ = model.policy.obs_to_tensor(obs)
    with torch.no_grad():
        dist = model.policy.get_distribution(obs_t, action_masks=np.asarray(mask)[None, :])
    return dist.distribution.probs[0].cpu().numpy().astype(np.float64)


def _state(world) -> State:
    return State(world.t, world.pos, world.hp, world.budget, world.path[0] if world.path else None)


def _trace_episode(task: tuple) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """최적 저장본(결정적)으로 한 판. 판단마다 후보·마스크·정책 확률과, 같은 입력을 받은 Greedy의 선택을 남긴다."""
    scenario, seed, verdict, overrides = task
    env = AriadneEnv(scenario, overrides)
    env.world_factory = _factory(verdict)
    store: dict[str, float] = {}
    env.on_tick = _dose_hook(store)
    obs, info = env.reset(seed=seed)
    greedy = Greedy(env.cfg)
    model = _AGENT.model
    rows = []
    done = False
    while not done:
        w = env.world
        mask = np.asarray(info["action_mask"], dtype=bool)
        valid = np.asarray(info["candidate_valid"], dtype=bool)
        cells = info["candidates"]
        probs = _policy_probs(model, obs, mask)
        action = _AGENT.act(obs, info)
        g = greedy.act(obs, info)  # 같은 관측·후보·마스크를 받은 Greedy
        risk = info["view"].risk_map()
        allowed = np.flatnonzero(mask)
        n = int(mask.sum())
        p = probs[allowed]
        p = p[p > 0]
        ent = float(-(p * np.log(p)).sum())
        rows.append({
            "scenario": scenario, "seed": seed, "index": len(rows), "t": w.t,
            "n_valid": int(valid.sum()), "n_allowed": n,
            "goal_valid": bool(valid[0]), "goal_allowed": bool(mask[0]),
            "action": action, "chose_goal": action == 0, "chosen_allowed": bool(mask[action]),
            "chose_here": (int(cells[action][0]), int(cells[action][1])) == w.pos,
            "argmax_match": action == int(np.argmax(probs)),
            "greedy_action": g, "same_as_greedy": action == g, "greedy_chose_goal": g == 0,
            "p_chosen": round(float(probs[action]), 4), "p_max": round(float(probs.max()), 4),
            "p_goal": round(float(probs[0]), 4),
            "entropy": round(ent, 4), "entropy_norm": round(ent / math.log(n), 4) if n > 1 else "",
            "risk_chosen": round(float(risk[tuple(cells[action])]), 4),
            "risk_min_allowed": round(float(risk[cells[allowed, 0], cells[allowed, 1]].min()), 4),
        })
        obs, _, done, _, info = env.step(action)
    w = env.world
    dose_top = max(store, key=store.get) if store else ""
    episode = {
        "scenario": scenario, "seed": seed, "outcome": w.outcome.name, "cause": _cause(w.outcome.name, w.killer or "", dose_top),
        "ticks": w.t, "hp": round(w.hp, 2), "decisions": len(rows), "killer": w.killer or "", "dose_top": dose_top,
    }
    return episode, rows


def _analyse_failure(task: tuple) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """실패한 판을 다시 돌려 막다른 상태 직전 판단들을 신의 탐색으로 사후 분석한다."""
    scenario, seed, verdict, overrides, expect = task
    started = time.perf_counter()
    env = AriadneEnv(scenario, overrides)
    env.world_factory = _factory(verdict)
    trace: list[State] = []
    hurt: list[tuple[int, tuple[int, int], float]] = []
    last = {"hp": None}

    def on_tick(world) -> None:
        if world.hp > 0.0:
            trace.append(_state(world))
        if last["hp"] is not None and world.hp < last["hp"]:
            hurt.append((world.t, world.pos, last["hp"] - world.hp))
        last["hp"] = world.hp

    env.on_tick = on_tick
    obs, info = env.reset(seed=seed)
    trace.append(_state(env.world))
    last["hp"] = env.world.hp
    greedy = Greedy(env.cfg)
    snaps = []
    done = False
    while not done:
        w = env.world
        view = info["view"]
        action = _AGENT.act(obs, info)
        snaps.append({
            "t": w.t, "state": _state(w), "cells": info["candidates"].copy(),
            "mask": np.asarray(info["action_mask"], dtype=bool).copy(), "action": action,
            "greedy": greedy.act(obs, info), "risk": view.risk_map().astype(np.float32),
            "known_cost": np.array(w.known_cost, copy=True),
            "point_prob": np.asarray(view.point_prob, dtype=np.float16).copy(),
            "point_confirmed": np.asarray(view.point_confirmed, dtype=bool).copy(),
            "field": np.asarray(view.field_estimate, dtype=np.float16).copy(),
            "reach": None if view.threat_reach is None else np.asarray(view.threat_reach, dtype=np.float16).copy(),
            "exposure": np.asarray(view.exposure, dtype=np.float16).copy(),
            "warning": float(view.warning_frac),
        })
        obs, _, done, _, info = env.step(action)
    w = env.world
    same = (w.outcome.name, w.t) == expect
    death_cell = w.pos
    replan = int(env.cfg["action"]["replan_every"])
    threshold = float(env.cfg["action"]["risk_filter_threshold"])

    fresh = board_cache.ReplayWorld(env.cfg, seed, verdict)
    solver = Solver(fresh.board, fresh.zone, fresh.layers, fresh.max_ticks, fresh.mode, fresh.goal, fresh.graph)
    dead_tick = solver.first_dead_tick(trace)
    cutoff = dead_tick if dead_tick is not None else w.t
    window = [i for i, s in enumerate(snaps) if s["t"] < cutoff][-WINDOW:]

    rows = []
    for i in window:
        s = snaps[i]
        st: State = s["state"]
        cells, mask, risk = s["cells"], s["mask"], s["risk"]
        # a. 사전 단서: 나중에 죽거나 다친 자리가 이 판단 때 공개 정보에 나타났는가
        if w.outcome.name in ("DEAD_INSTANT", "DEAD_LETHAL"):
            spots = [death_cell]
        elif w.outcome.name == "DEAD_HAZARD":
            spots = list(dict.fromkeys(cell for t, cell, _ in hurt if t > s["t"]))
        else:
            spots = []
        if spots:
            rr = np.array([c[0] for c in spots])
            cc = np.array([c[1] for c in spots])
            clue = float(risk[rr, cc].max())
            parts = {
                "point_prob": float(s["point_prob"][rr, cc].max()),
                "confirmed": bool(s["point_confirmed"][rr, cc].any()),
                "field": float(s["field"][rr, cc].max()),
                "reach": float(s["reach"][rr, cc].max()) if s["reach"] is not None else 0.0,
                "exposure": float(s["exposure"][rr, cc].max()),
            }
        else:
            # 시간 초과 등: 죽거나 다친 칸이 없다. 열은 같게 둔다
            clue, parts = float("nan"), dict.fromkeys(("point_prob", "confirmed", "field", "reach", "exposure"), "")
        # b. 회피 가능성: 허용된 후보마다 "그리로 갔으면 살 길이 남았나" (eval/filter_check.py의 _survives와 같은 방식)
        cand = []
        for j in np.flatnonzero(mask):
            target = (int(cells[j][0]), int(cells[j][1]))
            path = plan_path(s["known_cost"], st.pos, target, risk, w.risk_weight, w.graph)
            if target != st.pos and not path:
                ok = False
            else:
                after = solver.advance(st, path, replan)
                ok = after is not None and solver.solvable(after)
            on_path = [target] if not path else path
            pr = np.array([c[0] for c in on_path])
            pc = np.array([c[1] for c in on_path])
            cand.append({
                "slot": int(j), "survives": bool(ok), "cell_risk": float(risk[target]),
                "path_risk_max": float(risk[pr, pc].max()), "path_risk_mean": float(risk[pr, pc].mean()),
            })
        chosen = next(c for c in cand if c["slot"] == s["action"])
        greedy_c = next((c for c in cand if c["slot"] == s["greedy"]), None)
        alive = [c for c in cand if c["survives"] and c["slot"] != s["action"]]
        # c. 근거: 살 수 있던 후보가 공개 위험 지도에서 고른 후보보다 더 안전해 보였나
        if chosen["survives"] or not alive:
            evidence = ""
        else:
            best_alt = min(c["path_risk_max"] for c in alive)
            if best_alt < chosen["path_risk_max"] - 1e-6:
                evidence = "살 후보가 더 안전해 보임"
            elif best_alt <= chosen["path_risk_max"] + 1e-6:
                evidence = "구분 안 됨"
            else:
                evidence = "고른 후보가 더 안전해 보임"
        rows.append({
            "scenario": scenario, "seed": seed, "index": i, "t": s["t"], "steps_before_cutoff": len(window) - window.index(i),
            "n_allowed": int(mask.sum()), "action": s["action"], "chosen_survives": chosen["survives"],
            "alternatives_survive": len(alive), "greedy_action": s["greedy"],
            "greedy_survives": greedy_c["survives"] if greedy_c else "",
            "goal_allowed": bool(mask[0]), "goal_survives": next((c["survives"] for c in cand if c["slot"] == 0), ""),
            "chosen_path_risk": round(chosen["path_risk_max"], 4),
            "best_alt_path_risk": round(min(c["path_risk_max"] for c in alive), 4) if alive else "",
            "evidence": evidence, "clue": "" if math.isnan(clue) else round(clue, 4),
            "clue_strong": "" if math.isnan(clue) else clue >= threshold, "warning": s["warning"] > 0,
            **{f"clue_{k}": (round(v, 4) if isinstance(v, float) else v) for k, v in parts.items()},
            "candidates": json.dumps(cand),
        })

    clues = [r["clue"] for r in rows if r["clue"] != ""]
    avoid = [r for r in rows if not r["chosen_survives"] and r["alternatives_survive"] > 0]
    last = rows[-1] if rows else None
    summary = {
        "scenario": scenario, "seed": seed, "outcome": w.outcome.name, "killer": w.killer or "", "ticks": w.t,
        "reproduced": same, "dead_tick": dead_tick if dead_tick is not None else "",
        "dead_end_before_end": dead_tick is not None, "window": len(window),
        "clue_any": (max(clues) > 0) if clues else "", "clue_strong": (max(clues) >= threshold) if clues else "",
        "avoidable": bool(avoid), "avoidable_decisions": len(avoid),
        # 판단 시점(막다른 상태 전)에는 정의상 신이 아는 살 길이 있다. 마지막 판단에서 허용 후보 중 하나라도 그 길을 남겼는가
        "last_any_candidate_survives": (last["chosen_survives"] or last["alternatives_survive"] > 0) if last else "",
        "avoid_evidence": ";".join(sorted({r["evidence"] for r in avoid})),
        "greedy_would_survive": any(r["greedy_survives"] is True for r in avoid),
        "seconds": round(time.perf_counter() - started, 1),
    }
    return summary, rows


def cmd_trace(run: Path, config: str, workers: int, limit: int | None, max_failures: int | None) -> None:
    cfg = load_rl_config(config)
    out = out_dir(run)
    best = json.loads((out / "best.json").read_text(encoding="utf-8"))
    model = Path(best["path"])
    tasks_base = boards(cfg, limit)
    ep_path, dec_path = out / "trace_episodes.csv", out / "trace_decisions.csv"
    if not ep_path.exists():
        started = time.perf_counter()
        results = run_pool([(s, seed, v, cfg["overrides"]) for s, seed, v in tasks_base], _trace_episode, model, workers)
        write_rows(ep_path, [e for e, _ in results])
        write_rows(dec_path, [row for _, rows in results for row in rows])
        print(f"판단 기록: 판 {len(results)}개 ({time.perf_counter() - started:.0f}초)", flush=True)
    episodes = read_rows(ep_path)
    verdicts = {(s, seed): v for s, seed, v in tasks_base}

    rng = np.random.default_rng(SAMPLE_SEED)
    chosen = []
    for scenario in cfg["train_scenarios"]:
        failed = [e for e in episodes if e["scenario"] == scenario and e["outcome"] != "SUCCESS"]
        if max_failures is not None and len(failed) > max_failures:
            picks = sorted(rng.choice(len(failed), size=max_failures, replace=False))
            failed = [failed[i] for i in picks]
        chosen += failed
    fail_path, win_path = out / "failures.csv", out / "failure_decisions.csv"
    done = {(r["scenario"], int(r["seed"])) for r in read_rows(fail_path)}
    tasks = [
        (e["scenario"], int(e["seed"]), verdicts[(e["scenario"], int(e["seed"]))], cfg["overrides"], (e["outcome"], int(e["ticks"])))
        for e in chosen if (e["scenario"], int(e["seed"])) not in done
    ]
    (out / "failure_sample.json").write_text(json.dumps({
        "max_failures_per_scenario": max_failures, "sample_seed": SAMPLE_SEED,
        "method": "시나리오마다 실패한 판 중에서 numpy default_rng(sample_seed).choice로 고름 (max가 없으면 전부)",
        "chosen": [[e["scenario"], int(e["seed"])] for e in chosen],
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"실패 분석: 판 {len(chosen)}개 중 남은 {len(tasks)}개", flush=True)
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(str(model), False)) as pool:
        for k, (summary, rows) in enumerate(pool.map(_analyse_failure, tasks, chunksize=1), 1):
            write_rows(fail_path, [summary], append=True)
            write_rows(win_path, rows, append=True)
            if k % 10 == 0 or k == len(tasks):
                print(f"  {k}/{len(tasks)} ({time.perf_counter() - started:.0f}초)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("checkpoints", "compare", "criteria", "trace", "report"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--config", default="ppo_main")
    parser.add_argument("--old-run", type=Path, default=Path("outputs/rl/ppo_main_seed0"), help="criteria: 기준 3의 기존 학습")
    parser.add_argument("--old-config", default="ppo_main", help="criteria: 기존 학습의 설정 (그 모델의 관측 설정으로 돌린다)")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="시험 삼아 시나리오마다 앞의 몇 판만 쓴다")
    parser.add_argument("--max-failures", type=int, default=None, help="trace: 시나리오마다 분석할 실패한 판 수의 상한")
    parser.add_argument("--out", type=Path, default=OUTPUT, help="결과 폴더 (시험 삼아 돌릴 때 따로 둔다)")
    args = parser.parse_args()
    global OUT_ROOT
    OUT_ROOT = args.out if args.out.is_absolute() else ROOT / args.out
    workers = args.workers or max(1, (os.cpu_count() or 2) - 1)
    run = args.run if args.run.is_absolute() else ROOT / args.run
    if args.command == "checkpoints":
        cmd_checkpoints(run, args.config, workers, args.limit)
    elif args.command == "compare":
        cmd_compare(run, args.config, workers, args.limit)
    elif args.command == "criteria":
        old_run = args.old_run if args.old_run.is_absolute() else ROOT / args.old_run
        cmd_criteria(run, args.config, workers, args.limit, old_run, args.old_config)
    elif args.command == "trace":
        cmd_trace(run, args.config, workers, args.limit, args.max_failures)
    else:
        from ariadne_nav.eval.step5_diag_report import report

        report(run, args.config, out_dir(run))


if __name__ == "__main__":
    main()
