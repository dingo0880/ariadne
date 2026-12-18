"""Step 5 추출기 분리 짧은 비교 실험 (11/11). 학습은 `rl/train.py --probe --init-from`으로 한다.

조건 (PROGRESS.md 11/11 18:30에 규칙을 먼저 적었다)
  A 공유형 (ppo_path_risk), B 추출기 분리형 (ppo_split), C 분리형 + vf_coef 낮춤 (ppo_split_lowvf, 규칙에 맞을 때만)
  D 분리형 + 시간 초과 -10 (ppo_split_timeout, 11/20 시간 초과 보상 짧은 실험. B와 비교한다)
  모두 학습 시드 0, 40만 판단, 같은 학습 전 모델(outputs/rl/ppo_path_risk_seed0/initial.zip)에서 시작한다.

쓰는 판: 검증 판(2000000~2000099)만 쓴다. 비교 전용 판(2000100~)은 진단에만 쓰고,
합격 판정용 판(2000200~, holdout)과 시험 판(900000번대, 910000번대)은 쓰지 않는다.

실행 (PC):
  python -m ariadne_nav.eval.step5_split fixedset   # 검증 판에서 판단 500개 고정 묶음 (Random으로 둔 판)
  python -m ariadne_nav.eval.step5_split probs      # 저장본마다 고정 묶음의 행동 확률 (학습 전과 비교)
  python -m ariadne_nav.eval.step5_split decide     # C를 돌릴지와 C의 vf_coef (미리 적은 규칙)
  python -m ariadne_nav.eval.step5_split eval       # 검증 판 성공률·사망률·시간 초과율 (결정적·확률대로)
  python -m ariadne_nav.eval.step5_split summary    # 갱신 기록 요약 표

결과: outputs/step5_split/. 학습 저장본은 읽기만 한다.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from ariadne_nav.agents.greedy import Greedy
from ariadne_nav.agents.random_agent import RandomAgent
from ariadne_nav.env.ariadne_env import AriadneEnv
from ariadne_nav.eval.report import Paired, wilson
from ariadne_nav.eval.step5_diag import (
    NAMES, _episode, _factory, boards, checkpoint_list, pair, read_rows, run_pool, success_map, write_rows,
)
from ariadne_nav.rl.settings import load_rl_config

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "step5_split"
INITIAL = ROOT / "outputs" / "rl" / "ppo_path_risk_seed0" / "initial.zip"
RUNS = {
    "A": ROOT / "outputs" / "rl" / "split_A_shared_seed0",
    "B": ROOT / "outputs" / "rl" / "split_B_separate_seed0",
    "C": ROOT / "outputs" / "rl" / "split_C_separate_lowvf_seed0",
    "D": ROOT / "outputs" / "rl" / "split_D_timeout_seed0",
}
LABELS = {"A": "A 공유형", "B": "B 분리형", "C": "C 분리형 + vf_coef 낮춤", "D": "D 분리형 + 시간 초과 -10"}
CONFIG = "ppo_path_risk"  # 관측·판 설정. 세 조건 모두 같다 (분리 여부와 vf_coef는 관측에 영향이 없다)
OBS_KEYS = ("global", "local", "vector", "self", "cand", "cand_pos")
FIXED_SEED = 20261111
FIXED_BOARDS = 20
FIXED_SIZES = (167, 167, 166)
VF_GRID = (0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001)


def present() -> dict[str, Path]:
    return {c: p for c, p in RUNS.items() if (p / "final.zip").exists()}


# 1. 고정 묶음 -------------------------------------------------------------------------


def _random_board(task: tuple) -> dict[str, Any]:
    scenario, seed, verdict, overrides, key = task
    env = AriadneEnv(scenario, overrides)
    env.world_factory = _factory(verdict)
    obs, info = env.reset(seed=seed)
    agent = RandomAgent(np.random.default_rng(key))
    greedy = Greedy(env.cfg)
    rows: dict[str, list] = {k: [] for k in (*OBS_KEYS, "mask", "greedy", "random")}
    done = False
    while not done:
        mask = np.asarray(info["action_mask"], dtype=bool)
        g = greedy.act(obs, info)
        a = agent.act(obs, info)
        for k in OBS_KEYS:
            rows[k].append(np.asarray(obs[k], dtype=np.float32))
        rows["mask"].append(mask)
        rows["greedy"].append(g)
        rows["random"].append(a)
        obs, _, terminated, truncated, info = env.step(a)
        done = terminated or truncated
    out: dict[str, Any] = {k: np.stack(v) for k, v in rows.items()}
    out.update(scenario=scenario, seed=seed, outcome=env.world.outcome.name)
    return out


def cmd_fixedset(workers: int) -> None:
    cfg = load_rl_config(CONFIG)
    scenarios = list(cfg["train_scenarios"])
    rng = np.random.default_rng(FIXED_SEED)
    tasks = []
    for i, scenario in enumerate(scenarios):
        pool = [(s, seed, v) for s, seed, v in boards(cfg, role="validation") if s == scenario]
        pick = sorted(rng.choice(len(pool), size=FIXED_BOARDS, replace=False))
        tasks += [(scenario, pool[j][1], pool[j][2], cfg["overrides"], [FIXED_SEED, i, pool[j][1]]) for j in pick]
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        played = list(ex.map(_random_board, tasks, chunksize=1))
    parts: dict[str, list] = {k: [] for k in (*OBS_KEYS, "mask", "greedy", "random", "scenario", "seed", "t")}
    for i, (scenario, size) in enumerate(zip(scenarios, FIXED_SIZES)):
        mine = [b for b in played if b["scenario"] == scenario]
        index = [(bi, t) for bi, b in enumerate(mine) for t in range(len(b["mask"]))]
        chosen = sorted(rng.choice(len(index), size=size, replace=False))
        for c in chosen:
            bi, t = index[c]
            for k in (*OBS_KEYS, "mask", "greedy", "random"):
                parts[k].append(mine[bi][k][t])
            parts["scenario"].append(i)
            parts["seed"].append(mine[bi]["seed"])
            parts["t"].append(t)
    data = {k: np.stack(v) if k in (*OBS_KEYS, "mask") else np.asarray(v) for k, v in parts.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "fixed_val500.npz", **data)
    meta = {
        "scenarios": scenarios, "sizes": list(FIXED_SIZES), "boards_per_scenario": FIXED_BOARDS, "seed": FIXED_SEED,
        "boards": [[b["scenario"], b["seed"], b["outcome"], len(b["mask"])] for b in played],
        "decisions": int(len(data["mask"])),
        "goal_allowed": float(data["mask"][:, 0].mean()), "allowed_mean": float(data["mask"].sum(1).mean()),
        "note": "검증 판(2000000번대)에서 시나리오마다 판 20개를 무작위로 골라 Random으로 끝까지 두고, 그 판단에서 167·167·166개를 뽑았다. "
                "greedy는 그 상태에서 Greedy가 고를 후보 (표시만 했고 둔 것은 Random이다). 관측은 ppo_path_risk 설정 (경로 위험 포함).",
    }
    (OUT / "fixed_val500.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"고정 묶음 {meta['decisions']}개 (판 {len(played)}개, 목표 허용 {meta['goal_allowed']:.1%}, 허용 후보 평균 {meta['allowed_mean']:.1f}, "
          f"{time.perf_counter() - started:.0f}초)")


def load_fixed() -> dict[str, np.ndarray]:
    with np.load(OUT / "fixed_val500.npz") as f:
        return {k: f[k] for k in f.files}


# 2. 행동 확률 -------------------------------------------------------------------------


def _load(path: Path):
    from sb3_contrib import MaskablePPO

    return MaskablePPO.load(str(path), device="cpu", n_steps=1, n_envs=1)


def policy_probs(path: Path, data: dict[str, np.ndarray], batch: int = 100) -> np.ndarray:
    import torch

    model = _load(path)
    model.policy.set_training_mode(False)
    out = []
    with torch.no_grad():
        for i in range(0, len(data["mask"]), batch):
            obs_t, _ = model.policy.obs_to_tensor({k: data[k][i:i + batch] for k in OBS_KEYS})
            dist = model.policy.get_distribution(obs_t, action_masks=data["mask"][i:i + batch])
            out.append(dist.distribution.probs.cpu().numpy().astype(np.float64))
    return np.concatenate(out)


def prob_stats(p: np.ndarray, p0: np.ndarray, data: dict[str, np.ndarray], sel: np.ndarray) -> dict[str, float]:
    """허용 후보 위 분포의 통계. p0은 학습 전 모델."""
    mask = data["mask"][sel]
    p, p0 = np.where(mask, p[sel], 0.0), np.where(mask, p0[sel], 0.0)
    n = mask.sum(1)
    logp = np.log(np.where(mask, np.clip(p, 1e-12, None), 1.0))
    logp0 = np.log(np.where(mask, np.clip(p0, 1e-12, None), 1.0))
    ent = -(p * logp).sum(1)
    many = n >= 2
    arg = np.argmax(np.where(mask, p, -1.0), axis=1)
    arg0 = np.argmax(np.where(mask, p0, -1.0), axis=1)
    goal = mask[:, 0]
    return {
        "decisions": int(sel.sum()),
        "entropy": float(ent.mean()),
        "entropy_norm": float((ent[many] / np.log(n[many])).mean()),
        "p_max": float(p.max(1).mean()),
        "p_goal": float(p[goal, 0].mean()) if goal.any() else float("nan"),
        "uniform_p": float((1.0 / n).mean()),
        "tv_from_initial": float(0.5 * np.abs(p - p0).sum(1).mean()),
        "kl_from_initial": float((p * (logp - logp0)).sum(1).mean()),
        "argmax_goal": float((arg == 0).mean()),
        "argmax_greedy": float((arg == data["greedy"][sel]).mean()),
        "argmax_changed": float((arg != arg0).mean()),
    }


def model_list(run: Path) -> list[tuple[str, int, Path]]:
    return [("initial", 0, run / "initial.zip"), *checkpoint_list(run)]


def cmd_probs() -> None:
    data = load_fixed()
    cfg = load_rl_config(CONFIG)
    p0 = policy_probs(INITIAL, data)
    scen = {"all": np.ones(len(data["mask"]), dtype=bool)}
    for i, name in enumerate(cfg["train_scenarios"]):
        scen[name] = data["scenario"] == i
    rows = []
    for cond, run in present().items():
        for name, steps, path in model_list(run):
            p = policy_probs(path, data)
            if name == "initial":
                gap = float(np.abs(p - p0).max())
                if gap > 1e-6:
                    raise ValueError(f"{cond}의 학습 전 모델이 공통 학습 전 모델과 다릅니다 (최대 차이 {gap:.2e})")
            for s, sel in scen.items():
                rows.append({"condition": cond, "model": name, "steps": steps, "scenario": s, **prob_stats(p, p0, data, sel)})
            r = rows[-len(scen)]
            print(f"{cond} {name:>18s}: 엔트로피 {r['entropy']:.3f} (정규화 {r['entropy_norm']:.3f}), 최대 확률 {r['p_max']:.3f}, "
                  f"목표 확률 {r['p_goal']:.3f}, 학습 전과 TV {r['tv_from_initial']:.4f}, 가장 높은 후보가 Greedy와 같음 {r['argmax_greedy']:.1%}",
                  flush=True)
    write_rows(OUT / "fixed_probs.csv", rows)


# 3. C를 돌릴지와 vf_coef ---------------------------------------------------------------


def _steps(cond: str) -> list[dict[str, float]]:
    return [{k: float(v) for k, v in r.items()} for r in read_rows(RUNS[cond] / "probe_steps.csv")]


def _head_change(run: Path) -> float:
    from stable_baselines3.common.save_util import load_from_zip_file

    _, a, _ = load_from_zip_file(str(run / "initial.zip"), device="cpu")
    _, b, _ = load_from_zip_file(str(run / "final.zip"), device="cpu")
    keys = [k for k in a["policy"] if k.startswith("action_net.")]
    return float(math.sqrt(sum(float(((b["policy"][k] - a["policy"][k]) ** 2).sum()) for k in keys)))


def predicted_coef(rows: list[dict[str, float]], vf_coef: float, base: float, max_norm: float) -> np.ndarray:
    pi = np.array([r["g_pi_side"] for r in rows])
    val = np.array([r["g_val"] for r in rows]) * (vf_coef / base)
    return np.minimum(1.0, max_norm / (np.sqrt(pi ** 2 + val ** 2) + 1e-6))


def cmd_decide() -> None:
    probs = [r for r in read_rows(OUT / "fixed_probs.csv") if r["model"] == "final" and r["scenario"] == "all"]
    tv = {r["condition"]: float(r["tv_from_initial"]) for r in probs}
    head = {c: _head_change(RUNS[c]) for c in ("A", "B")}
    rule1 = tv["B"] < 2 * tv["A"]
    rule2 = head["B"] < 2 * head["A"]
    b_cfg = load_rl_config("ppo_split")
    base, max_norm = float(b_cfg["ppo"]["vf_coef"]), float(b_cfg["ppo"]["max_grad_norm"])
    rows = _steps("B")
    grid = []
    for c in VF_GRID:
        coef = predicted_coef(rows, c, base, max_norm)
        grid.append({"vf_coef": c, "share_coef_ge_0.9": float(np.mean(coef >= 0.9)), "median_coef": float(np.median(coef)),
                     "p10_coef": float(np.percentile(coef, 10))})
    ok = [g for g in grid if g["share_coef_ge_0.9"] >= 0.9]
    chosen = max(ok, key=lambda g: g["vf_coef"]) if ok else min(grid, key=lambda g: g["vf_coef"])
    result = {
        "rule": "PROGRESS.md 11/11 18:30: 고정 묶음 TV(B) < 2×TV(A) 또는 점수기 변화(B) < 2×점수기 변화(A)이면 C를 돌린다",
        "tv_from_initial": tv, "head_change": head,
        "rule1_tv_small": bool(rule1), "rule2_head_small": bool(rule2), "run_c": bool(rule1 or rule2),
        "vf_grid": grid, "vf_coef_for_c": chosen["vf_coef"], "vf_rule_met": bool(ok),
        "vf_method": "B의 모든 최적화 기록에서 예상 계수 min(1, 0.5/√(정책 쪽² + (c/0.5)²·가치²))가 0.9 이상인 비율이 90% 이상인 가장 큰 c",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "decide.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=1))


# 4. 검증 판 평가 -----------------------------------------------------------------------


def eval_jobs() -> list[tuple[str, Path | None, bool]]:
    jobs: list[tuple[str, Path | None, bool]] = [("ppo@initial_det", INITIAL, False), ("ppo@initial_sample", INITIAL, True)]
    for cond, run in present().items():
        jobs += [(f"ppo@{cond}_final_det", run / "final.zip", False), (f"ppo@{cond}_final_sample", run / "final.zip", True)]
    jobs.append(("greedy", None, False))
    return jobs


def cmd_eval(workers: int, limit: int | None) -> None:
    cfg = load_rl_config(CONFIG)
    base = boards(cfg, limit, role="validation")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "val_episodes.csv"
    done = Counter(r["method"] for r in read_rows(path))
    for method, model, sampled in eval_jobs():
        if done.get(method, 0) == len(base):
            continue
        if done.get(method, 0):
            raise ValueError(f"{method}: 일부만 기록돼 있습니다. 그 줄을 지우고 다시 돌리세요")
        started = time.perf_counter()
        rows = run_pool([(method, s, seed, v, cfg["overrides"]) for s, seed, v in base], _episode, model, workers, sampled=sampled)
        for row in rows:
            row["model"] = str(model) if model else ""
        write_rows(path, rows, append=True)
        rate = np.mean([r["outcome"] == "SUCCESS" for r in rows])
        print(f"{method}: {rate:.1%} ({time.perf_counter() - started:.0f}초)", flush=True)
    summarize_eval(cfg)


def outcome_table(rows: list[dict[str, str]], method: str, scenarios: list[str]) -> dict[str, Any]:
    mine = [r for r in rows if r["method"] == method]
    out: dict[str, Any] = {"method": method, "boards": len(mine)}
    k = sum(r["outcome"] == "SUCCESS" for r in mine)
    lo, hi = wilson(k, len(mine))
    out.update(success=k / max(len(mine), 1), success_lo=lo, success_hi=hi)
    for s in scenarios:
        sub = [r for r in mine if r["scenario"] == s]
        n = max(len(sub), 1)
        out[f"{s}_success"] = sum(r["outcome"] == "SUCCESS" for r in sub) / n
        out[f"{s}_death"] = sum(r["outcome"].startswith("DEAD") for r in sub) / n
        out[f"{s}_timeout"] = sum(r["outcome"] == "TIMEOUT" for r in sub) / n
        out[f"{s}_other"] = 1 - out[f"{s}_success"] - out[f"{s}_death"] - out[f"{s}_timeout"]
        out[f"{s}_decisions"] = float(np.mean([int(r["decisions"]) for r in sub])) if sub else float("nan")
    return out


def summarize_eval(cfg: dict[str, Any]) -> None:
    rows = read_rows(OUT / "val_episodes.csv")
    scenarios = list(cfg["train_scenarios"])
    methods = list(dict.fromkeys(r["method"] for r in rows))
    table = [outcome_table(rows, m, scenarios) for m in methods]
    write_rows(OUT / "val_summary.csv", table)
    def name(cond: str, kind: str) -> str:
        return f"ppo@initial_{kind}" if cond == "initial" else f"ppo@{cond}_final_{kind}"

    pairs = []
    for kind in ("det", "sample"):
        for a, b in (("B", "A"), ("C", "A"), ("C", "B"), ("D", "B"), ("D", "A"),
                     ("A", "initial"), ("B", "initial"), ("C", "initial"), ("D", "initial")):
            ma, mb = name(a, kind), name(b, kind)
            if ma in methods and mb in methods:
                p: Paired = pair(success_map(rows, ma), success_map(rows, mb))
                lo, hi = p.interval
                pairs.append({"first": ma, "second": mb, "wins": p.wins, "losses": p.losses, "total": p.total,
                              "difference": p.difference, "ci_low": lo, "ci_high": hi, "p": p.p_value})
    write_rows(OUT / "val_pairs.csv", pairs)
    for t in table:
        print(f"{t['method']:>22s}: {t['success']:.1%} [{t['success_lo']:.1%}, {t['success_hi']:.1%}] | " + " | ".join(
            f"{NAMES[s]} 성공 {t[f'{s}_success']:.0%} 사망 {t[f'{s}_death']:.0%} 시간 초과 {t[f'{s}_timeout']:.0%}" for s in scenarios))
    for p in pairs:
        print(f"{p['first']} 대 {p['second']}: {p['difference']:+.1%} [{p['ci_low']:+.1%}, {p['ci_high']:+.1%}] "
              f"{p['wins']}:{p['losses']} p={p['p']:.3f} (방향만 본다)")


# 5. 갱신 기록 요약 ---------------------------------------------------------------------

STEP_KEYS = (
    "g_pol", "g_ent", "g_val", "g_total", "clip_coef", "g_pi_side", "g_pi_side_clipped", "g_val_on_pi_side",
    "frac_below_eps_pi", "frac_below_eps_pi_unclipped", "frac_below_eps_head", "frac_below_eps_pi_extractor",
    "frac_adam_v_below_eps_pi", "dtheta_pi_side", "dtheta_value_side",
    "dtheta_pi.global_map", "dtheta_pi.context", "dtheta_pi.candidate", "dtheta_head.hidden", "dtheta_head.last",
    "entropy", "approx_kl", "clip_fraction", "explained_variance", "value_loss",
)


def _phase(rows: list[dict[str, float]], phase: str) -> list[dict[str, float]]:
    last = max(r["rollout"] for r in rows)
    if phase == "처음 10 rollout":
        return [r for r in rows if r["rollout"] < 10]
    if phase == "마지막 10 rollout":
        return [r for r in rows if r["rollout"] > last - 10]
    return rows


def cmd_summary() -> None:
    from stable_baselines3.common.save_util import load_from_zip_file

    from ariadne_nav.rl.probe import GROUP_NAMES, group_of

    out_rows = []
    for cond, run in present().items():
        rows = _steps(cond)
        for phase in ("처음 10 rollout", "마지막 10 rollout", "전체"):
            sub = _phase(rows, phase)
            row: dict[str, Any] = {"condition": cond, "phase": phase, "updates": len(sub)}
            for k in STEP_KEYS:
                v = np.array([r[k] for r in sub])
                row[f"{k}_median"] = float(np.median(v))
                if k == "clip_coef":
                    row["clip_coef_p10"] = float(np.percentile(v, 10))
                    row["clip_coef_p90"] = float(np.percentile(v, 90))
                    row["clipped_share"] = float(np.mean(v < 1.0))
                    row["coef_ge_0.9_share"] = float(np.mean(v >= 0.9))
            out_rows.append(row)
    write_rows(OUT / "probe_summary.csv", out_rows)

    moved = []
    for cond, run in present().items():
        _, a, _ = load_from_zip_file(str(run / "initial.zip"), device="cpu")
        _, b, _ = load_from_zip_file(str(run / "final.zip"), device="cpu")
        sums: dict[str, list[float]] = {g: [0.0, 0.0] for g in GROUP_NAMES}
        seen = set()
        for k, v0 in a["policy"].items():
            if k.startswith("pi_features_extractor.") or (k.startswith("vf_features_extractor.") and not run_split(run)):
                continue  # 같은 텐서의 다른 이름
            if k in seen:
                continue
            seen.add(k)
            g = group_of(k)
            sums[g][0] += float(((b["policy"][k] - v0) ** 2).sum())
            sums[g][1] += float((v0 ** 2).sum())
        for g, (d, n) in sums.items():
            if n > 0:
                moved.append({"condition": cond, "group": g, "change": math.sqrt(d), "initial_norm": math.sqrt(n),
                              "relative": math.sqrt(d) / math.sqrt(n)})
    write_rows(OUT / "param_change.csv", moved)
    for r in out_rows:
        if r["phase"] != "전체":
            continue
        print(f"{r['condition']}: 자르기 계수 중앙값 {r['clip_coef_median']:.3f} (잘린 비율 {r['clipped_share']:.0%}), "
              f"정책 기울기(정책 쪽) {r['g_pi_side_median']:.4f}, 가치 항 {r['g_val_median']:.3f}, "
              f"자른 뒤 eps 미만 {r['frac_below_eps_pi_median']:.1%} (안 잘랐다면 {r['frac_below_eps_pi_unclipped_median']:.1%}), "
              f"정책 쪽 갱신 크기 {r['dtheta_pi_side_median']:.2e}")
    for m in moved:
        if m["group"].startswith(("head", "pi.context", "pi.candidate", "vf.out")):
            print(f"  {m['condition']} {m['group']}: 학습 전→후 변화 {m['change']:.4f} (처음 크기의 {m['relative']:.1%})")


def run_split(run: Path) -> bool:
    info = json.loads((run / "run.json").read_text(encoding="utf-8"))
    return not bool(info["config"]["network"].get("share_features_extractor", True))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("fixedset", "probs", "decide", "eval", "summary"))
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="eval: 시험 삼아 시나리오마다 앞의 몇 판만")
    args = parser.parse_args()
    workers = args.workers or max(1, (os.cpu_count() or 2) - 1)
    if args.command == "fixedset":
        cmd_fixedset(workers)
    elif args.command == "probs":
        cmd_probs()
    elif args.command == "decide":
        cmd_decide()
    elif args.command == "eval":
        cmd_eval(workers, args.limit)
    else:
        cmd_summary()


if __name__ == "__main__":
    main()
