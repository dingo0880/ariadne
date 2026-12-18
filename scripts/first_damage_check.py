"""첫 피해 전후 진단 (11/26 사용자 지시). B, 방사능 검증 판, 재학습 없음, 탐색용.

B(시드 0·1·2의 final.zip, 결정적)가 퍼짐형·누적 피해(FieldLayer, Damage.CUMULATIVE) 위험에서 처음 피해를 받은
틱 t1의 전후 판단을 본다. 위험은 이름이 아니라 성질로 고른다. 규칙은 PROGRESS.md 11/26에 먼저 적었다.

- 볼 판단: 진입 판단(t1 전 마지막 판단)과 t1 뒤 처음 세 판단(R1~R3, 죽기 전까지).
- 살아갈 후보: 그 판단에서 고를 수 있던 후보마다 판을 복제해, 그 후보로 다음 판단 시점까지 실제 규칙대로 움직인다.
  그 상태에서 신이 남은 시간 안에 목표까지 살아갈 길이 있으면 살아갈 후보다 (도착하면 산 것, 죽으면 아닌 것).
  B가 실제로 고른 후보의 복제 결과는 실제 진행과 같아야 한다 (판단마다 확인).
- 공개 정보: 그 판단의 관측 cand 열, B의 정책 확률, Greedy가 고를 후보.
숨은 정보(신의 판정)는 사후 분석에만 쓴다.

  python scripts/first_damage_check.py run [--workers 15] [--limit N]
  python scripts/first_damage_check.py summary
결과: outputs/step5_first_damage/
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from ariadne_nav.config import load_config
from ariadne_nav.core.world import Outcome
from ariadne_nav.env.ariadne_env import AriadneEnv
from ariadne_nav.eval.runner import make_agent
from ariadne_nav.eval.step5_diag import _factory, boards, read_rows, write_rows
from ariadne_nav.hazards.layers import FieldLayer
from ariadne_nav.hazards.model import Damage
from ariadne_nav.rl.settings import load_rl_config

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "step5_first_damage"
RUNS = ROOT / "outputs" / "rl"
SCENARIO = "radiation"
SEEDS = (0, 1, 2)
CONFIG = "ppo_path_risk"
RECORDS = ROOT / "outputs" / "step5_seeds" / "val_episodes.csv"
AFTER = 3  # 첫 피해 뒤 볼 판단 수
# 관측 cand 열 (env/candidate_obs.py): 목표 쪽 전진 3, 가는 시간 4, 칸 위험 5, 시간 여유 7, 길 위험 합 10, 길 위험 최대 11
COLS = {"progress": 3, "travel": 4, "cell_risk": 5, "slack": 7, "path_sum": 10, "path_max": 11}
# AUC 방향: 낮을수록 살아갈 후보(L) / 높을수록 살아갈 후보(H)
DIRECTION = {"path_sum": "L", "path_max": "L", "cell_risk": "L", "travel": "L", "progress": "H", "slack": "H", "B_prob": "H"}
# 판정 문턱 (PROGRESS.md 11/26)
AUC_YES, AUC_NO, LIFT_YES, LIFT_NO = 0.70, 0.60, 0.15, 0.05

_AGENTS: dict[int, Any] = {}


def _agent(seed: int):
    if seed not in _AGENTS:
        from ariadne_nav.rl.agent import PPOAgent

        _AGENTS[seed] = PPOAgent(RUNS / f"split_B_separate_seed{seed}" / "final.zip")
    return _AGENTS[seed]


def _probs(model, obs: dict[str, np.ndarray], mask: np.ndarray) -> np.ndarray:
    import torch

    with torch.no_grad():
        obs_t, _ = model.policy.obs_to_tensor(obs)
        dist = model.policy.get_distribution(obs_t, action_masks=mask[None])
        return dist.distribution.probs[0].cpu().numpy().astype(np.float64)


def _field_dose(world) -> dict[str, float]:
    """이번 틱에 퍼짐형·누적 피해 위험에서 받은 피해 (성질로 고른다. 이름은 보고용)."""
    out = {}
    for layer in world.layers:
        if isinstance(layer, FieldLayer) and layer.spec.damage is Damage.CUMULATIVE:
            d = float(layer.concentration(world.pos)) * float(layer.spec.damage_per_tick)
            if d > 0.0:
                out[layer.spec.name] = out.get(layer.spec.name, 0.0) + d
    return out


def _path_sum(f: float) -> float:
    return math.inf if f >= 1.0 else -math.log1p(-f)


def auc(values: np.ndarray, surv: np.ndarray, direction: str) -> float | None:
    """판단 안 AUC: 살아갈 후보가 아닌 후보보다 '좋은' 쪽일 확률 (같으면 0.5)."""
    s, n = values[surv], values[~surv]
    if not len(s) or not len(n):
        return None
    a, b = s[:, None], n[None, :]
    better = (a < b) if direction == "L" else (a > b)
    tie = a == b
    return float((better.sum() + 0.5 * tie.sum()) / (len(s) * len(n)))


def rule_choice(feats: dict[str, np.ndarray], allowed: np.ndarray) -> int:
    """공개 규칙: 길 위험 합이 가장 낮은 허용 후보 (같으면 목표 쪽 전진이 큰 것, 그다음 번호)."""
    idx = list(np.flatnonzero(allowed))
    return int(min(idx, key=lambda i: (feats["path_sum"][i], -feats["progress"][i], i)))


class _Solver:
    """판마다 신의 탐색기 하나. 같은 상태는 다시 풀지 않는다."""

    def __init__(self, env: AriadneEnv, board: int, verdict):
        from ariadne_nav.core.solver import Solver
        from ariadne_nav.rl import board_cache

        fresh = board_cache.ReplayWorld(env.cfg, board, verdict)
        self.solver = Solver(fresh.board, fresh.zone, fresh.layers, fresh.max_ticks, fresh.mode, fresh.goal, fresh.graph)
        self.cache: dict[tuple, bool] = {}
        self.seconds = 0.0
        self.calls = 0

    def solvable(self, world) -> bool:
        from ariadne_nav.core.solver import State

        key = (int(world.t), tuple(int(x) for x in world.pos), float(world.hp), float(world.budget),
               tuple(int(x) for x in world.path[0]) if world.path else None)
        if key not in self.cache:
            t0 = time.perf_counter()
            self.cache[key] = bool(self.solver.solvable(State(*key)))
            self.seconds += time.perf_counter() - t0
            self.calls += 1
        return self.cache[key]


def _branches(snap: AriadneEnv, info: dict[str, Any], solver: _Solver) -> list[dict[str, Any]]:
    out = []
    for a in np.flatnonzero(info["action_mask"]):
        c = copy.deepcopy(snap)
        _, _, done, _, _ = c.step(int(a))
        w = c.world
        if w.outcome is Outcome.SUCCESS:
            surv, how = True, "도착"
        elif done:
            surv, how = False, w.outcome.name
        else:
            surv, how = solver.solvable(w), "신"
        out.append({"action": int(a), "survivable": surv, "how": how, "t_after": int(w.t),
                    "pos_after": tuple(int(x) for x in w.pos), "hp_after": float(w.hp), "outcome_after": w.outcome.name})
    return out


def run_episode(task: tuple) -> dict[str, Any]:
    seed, board, verdict, expect = task
    started = time.perf_counter()
    overrides = load_rl_config(CONFIG)["overrides"]
    cfg = load_config(SCENARIO, overrides)
    agent = _agent(seed)
    greedy = make_agent("greedy", cfg, board)
    env = AriadneEnv(SCENARIO, overrides)
    env.world_factory = _factory(verdict)
    state: dict[str, Any] = {"t1": None, "dose": {}, "hp_t1": None, "dose_t1": None}

    def hook(world) -> None:
        d = _field_dose(world)
        for k, v in d.items():
            state["dose"][k] = state["dose"].get(k, 0.0) + v
        if d and state["t1"] is None:
            state["t1"] = int(world.t)
            state["hp_t1"] = float(world.hp)
            state["dose_t1"] = float(sum(d.values()))

    env.on_tick = hook
    obs, info = env.reset(seed=board)
    solver: _Solver | None = None
    decisions: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    after = 0
    k = 0
    done = False
    # 사망 판은 R3 뒤에도 살아갈 후보가 처음 없어지는 판단까지 이어 본다 (보조, 본 실행 전에 더함)
    extend = expect[0] == "DEAD_HAZARD"
    sealed = False
    while not done:
        before_t1 = state["t1"] is None
        if not before_t1 and (sealed or (after >= AFTER and not extend)):
            # 볼 판단을 다 봤으면 복제 없이 끝까지 간다
            action = agent.act(obs, info)
            obs, _, done, _, info = env.step(action)
            k += 1
            continue
        env.on_tick = None
        snap = copy.deepcopy(env)
        env.on_tick = hook
        action = int(agent.act(obs, info))
        dec_obs, dec_info = obs, info
        obs, _, done, _, info = env.step(action)
        if before_t1 and state["t1"] is None:
            k += 1
            continue  # 아직 첫 피해 전이고 이 판단도 첫 피해로 이어지지 않았다
        kind = "진입" if before_t1 else f"R{after + 1}"
        if not before_t1:
            after += 1
        if solver is None:
            solver = _Solver(env, board, verdict)
        branch = _branches(snap, dec_info, solver)
        w = env.world
        mine = next(b for b in branch if b["action"] == action)
        same = (mine["t_after"], mine["pos_after"], mine["hp_after"], mine["outcome_after"]) == (
            int(w.t), tuple(int(x) for x in w.pos), float(w.hp), w.outcome.name)
        mask = np.asarray(dec_info["action_mask"], dtype=bool)
        cand = dec_obs["cand"]
        feats = {name: cand[:, col].astype(np.float64) for name, col in COLS.items()}
        feats["path_sum"] = np.array([_path_sum(float(x)) for x in cand[:, COLS["path_sum"]]])
        feats["B_prob"] = _probs(agent.model, dec_obs, mask)
        g_action = int(greedy.act(dec_obs, dec_info))
        allowed = np.flatnonzero(mask)
        surv_of = {b["action"]: b["survivable"] for b in branch}
        surv = np.array([surv_of[i] for i in allowed])
        if not surv.any():
            sealed = True
        r_action = rule_choice(feats, mask)
        row = {
            "seed": seed, "board": board, "kind": kind, "k": k, "t": int(dec_info["t"]), "t1": state["t1"],
            "hp": float(dec_info["view"].hp), "allowed": int(allowed.size), "n_surv": int(surv.sum()),
            "B_action": action, "B_surv": bool(surv_of[action]), "B_mass_surv": float(feats["B_prob"][allowed][surv].sum()),
            "rule_action": r_action, "rule_surv": bool(surv_of[r_action]),
            "greedy_action": g_action, "greedy_surv": bool(surv_of.get(g_action, False)),
            "random_rate": float(surv.mean()), "branch_matches_real": same,
            "B_path_sum": feats["path_sum"][action], "rule_path_sum": feats["path_sum"][r_action],
            "min_path_sum": float(feats["path_sum"][allowed].min()),
        }
        for name, direction in DIRECTION.items():
            value = auc(feats[name][allowed], surv, direction)
            row[f"auc_{name}"] = "" if value is None else value
        decisions.append(row)
        for i in allowed:
            b = next(x for x in branch if x["action"] == i)
            candidates.append({"seed": seed, "board": board, "kind": kind, "t": row["t"], "action": int(i),
                               "row": int(dec_info["candidates"][i][0]), "col": int(dec_info["candidates"][i][1]),
                               "survivable": b["survivable"], "how": b["how"], "hp_after": round(b["hp_after"], 3),
                               "B_chose": int(i) == action, "rule_chose": int(i) == r_action, "greedy_chose": int(i) == g_action,
                               **{name: float(feats[name][i]) for name in DIRECTION}})
        k += 1
    w = env.world
    episode = {
        "seed": seed, "board": board, "outcome": w.outcome.name, "ticks": int(w.t),
        "reproduced": (w.outcome.name, int(w.t)) == expect, "t1": state["t1"] if state["t1"] is not None else "",
        "hp_t1": state["hp_t1"] if state["hp_t1"] is not None else "",
        "dose_t1": state["dose_t1"] if state["dose_t1"] is not None else "",
        "field_dose": json.dumps({k: round(v, 3) for k, v in state["dose"].items()}),
        "decisions_seen": len(decisions), "solver_calls": solver.calls if solver else 0,
        "solver_seconds": round(solver.seconds, 1) if solver else 0.0, "seconds": round(time.perf_counter() - started, 1),
    }
    return {"episode": episode, "decisions": decisions, "candidates": candidates}


def cmd_run(workers: int, limit: int | None) -> None:
    cfg = load_rl_config(CONFIG)
    verdicts = {seed: v for s, seed, v in boards(cfg, role="validation") if s == SCENARIO}
    old = {(int(r["method"].split("_s")[1][0]), int(r["seed"])): (r["outcome"], int(r["ticks"]))
           for r in read_rows(RECORDS) if r["scenario"] == SCENARIO and r["method"] in {f"ppo@B_s{s}_det" for s in SEEDS}}
    tasks = []
    for s in SEEDS:
        seeds = sorted(verdicts)[:limit] if limit else sorted(verdicts)
        tasks += [(s, b, verdicts[b], old[(s, b)]) for b in seeds]
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, r in enumerate(pool.map(run_episode, tasks, chunksize=1), 1):
            results.append(r)
            if i % 25 == 0 or i == len(tasks):
                print(f"{i}/{len(tasks)}판, {(time.perf_counter() - started) / 60:.1f}분", flush=True)
    write_rows(OUT / "episodes.csv", [r["episode"] for r in results])
    write_rows(OUT / "decisions.csv", [d for r in results for d in r["decisions"]])
    write_rows(OUT / "candidates.csv", [c for r in results for c in r["candidates"]])
    bad = [(r["episode"]["seed"], r["episode"]["board"]) for r in results if not r["episode"]["reproduced"]]
    mism = [(d["seed"], d["board"], d["kind"]) for r in results for d in r["decisions"] if not d["branch_matches_real"]]
    print(f"재현 안 된 판 {len(bad)}: {bad}")
    print(f"복제 결과가 실제와 다른 판단 {len(mism)}: {mism[:10]}")
    if bad or mism:
        raise SystemExit("재현 또는 복제 확인이 실패했습니다. 멈추고 확인합니다")
    cmd_summary()


# 요약 ------------------------------------------------------------------------------------


def _mean(xs: list[float]) -> float:
    return float(np.mean(xs)) if xs else float("nan")


def _block(rows: list[dict[str, str]]) -> dict[str, Any]:
    """판단 묶음 하나의 수치."""
    split = [r for r in rows if 0 < int(r["n_surv"]) < int(r["allowed"])]
    out: dict[str, Any] = {
        "판단": len(rows),
        "살아갈 후보 없음 (이미 막다른 상태)": sum(int(r["n_surv"]) == 0 for r in rows),
        "모든 후보가 살아갈 후보": sum(int(r["n_surv"]) == int(r["allowed"]) for r in rows),
        "갈림 판단": len(split),
        "B가 살아갈 후보를 고름 (전체 판단)": sum(r["B_surv"] == "True" for r in rows),
    }
    if split:
        out["판단 안 AUC 평균"] = {name: round(_mean([float(r[f"auc_{name}"]) for r in split if r[f"auc_{name}"] != ""]), 3)
                              for name in DIRECTION}
        out["공개 규칙 적중률"] = round(_mean([r["rule_surv"] == "True" for r in split]), 3)
        out["무작위 기대"] = round(_mean([float(r["random_rate"]) for r in split]), 3)
        out["B 적중률"] = round(_mean([r["B_surv"] == "True" for r in split]), 3)
        out["B가 살아갈 후보에 준 확률 합 평균"] = round(_mean([float(r["B_mass_surv"]) for r in split]), 3)
        out["Greedy 적중률"] = round(_mean([r["greedy_surv"] == "True" for r in split]), 3)
        out["B는 놓치고 공개 규칙은 맞힌 판단"] = sum(r["B_surv"] != "True" and r["rule_surv"] == "True" for r in split)
        out["B는 맞히고 공개 규칙은 놓친 판단"] = sum(r["B_surv"] == "True" and r["rule_surv"] != "True" for r in split)
    return out


def _judge(block: dict[str, Any]) -> str:
    if not block.get("갈림 판단"):
        return "갈림 판단이 없어 판정할 수 없다"
    a = block["판단 안 AUC 평균"]["path_sum"]
    lift = block["공개 규칙 적중률"] - block["무작위 기대"]
    if a >= AUC_YES and lift >= LIFT_YES:
        return "그때 공개 정보로 살아갈 후보를 구별할 수 있었다"
    if a <= AUC_NO or lift <= LIFT_NO:
        return "그때 공개 정보로는 구별하기 어려웠다"
    return "부분적으로 구별된다"


def cmd_summary() -> None:
    eps = read_rows(OUT / "episodes.csv")
    decs = read_rows(OUT / "decisions.csv")
    outcome = {(r["seed"], r["board"]): r["outcome"] for r in eps}
    lines = [f"B 방사능 검증 판 {len(eps)}판 (시드 0·1·2 final.zip 결정적). 탐색용이다.",
             f"재현 {sum(r['reproduced'] == 'True' for r in eps)}/{len(eps)}, "
             f"복제 결과가 실제와 같은 판단 {sum(r['branch_matches_real'] == 'True' for r in decs)}/{len(decs)}"]
    for o in ("DEAD_HAZARD", "SUCCESS", "TIMEOUT"):
        sub = [r for r in eps if r["outcome"] == o]
        hit = [r for r in sub if r["t1"] != ""]
        lines.append(f"- {o}: {len(sub)}판, 퍼짐형·누적 위험에서 피해를 받은 판 {len(hit)}"
                     + (f", 첫 피해 틱 중앙값 {np.median([int(r['t1']) for r in hit]):.0f}" if hit else ""))
    verdict: dict[str, Any] = {}
    groups = (("사망 판", "DEAD_HAZARD"), ("성공 판", "SUCCESS"), ("시간 초과 판", "TIMEOUT"))
    for name, o in groups:
        sub = [r for r in decs if outcome[(r["seed"], r["board"])] == o]
        if not sub:
            continue
        lines.append(f"\n## {name}")
        for kinds, label in ((("R1", "R2", "R3"), "첫 피해 뒤 R1~R3"), (("진입",), "진입 판단"), (("R1",), "R1"),
                             (("R2",), "R2"), (("R3",), "R3")):
            block = _block([r for r in sub if r["kind"] in kinds])
            lines.append(f"\n### {label}")
            for key, value in block.items():
                lines.append(f"- {key}: {value}")
            if name == "사망 판" and label == "첫 피해 뒤 R1~R3":
                verdict["주 대상 (사망 판, R1~R3)"] = block
                verdict["판정"] = _judge(block)
            if label in ("진입 판단", "첫 피해 뒤 R1~R3"):
                verdict[f"{name} {label} 판정 (참고)"] = _judge(block)
    # 사망 판: 볼 판단 중 언제부터 살아갈 후보가 없었나
    dead = [r for r in eps if r["outcome"] == "DEAD_HAZARD" and r["t1"] != ""]
    sealed: dict[str, int] = {}
    for r in dead:
        mine = sorted((d for d in decs if (d["seed"], d["board"]) == (r["seed"], r["board"])), key=lambda d: int(d["t"]))
        first_none = next((d["kind"] for d in mine if int(d["n_surv"]) == 0), "볼 판단 안에서는 늘 있음")
        sealed[first_none] = sealed.get(first_none, 0) + 1
    lines.append(f"\n## 사망 판: 살아갈 후보가 처음 없어진 판단 → {sealed}")
    verdict["사망 판: 살아갈 후보가 처음 없어진 판단"] = sealed
    # 보조 (본 실행 전에 더함): 사망 판마다 살아갈 후보가 없어지기 직전의 마지막 갈림 판단
    last = []
    for r in dead:
        mine = sorted((d for d in decs if (d["seed"], d["board"]) == (r["seed"], r["board"])), key=lambda d: int(d["t"]))
        cut = next((i for i, d in enumerate(mine) if int(d["n_surv"]) == 0), len(mine))
        split = [d for d in mine[:cut] if 0 < int(d["n_surv"]) < int(d["allowed"])]
        if split:
            last.append(split[-1])
    block = _block(last)
    lines.append(f"\n## 보조: 사망 판의 마지막 갈림 판단 ({len(last)}판, 본 실행 전에 더함, 판정에 안 씀)")
    lines.append(f"- 판단 종류: {dict(sorted(Counter(d['kind'] for d in last).items()))}")
    lines.append(f"- 그 판단 때 체력 중앙값 {np.median([float(d['hp']) for d in last]):.1f}" if last else "- 없음")
    for key, value in block.items():
        lines.append(f"- {key}: {value}")
    verdict["보조: 사망 판의 마지막 갈림 판단"] = block
    verdict["보조: 마지막 갈림 판단 기준 (참고)"] = _judge(block)
    first = [float(r["dose_t1"]) for r in dead if r.get("dose_t1", "") != ""]
    if first:
        lines.append(f"- 사망 판 첫 피해 틱의 피해량: 중앙값 {np.median(first):.2f}, 1 미만 {sum(x < 1 for x in first)}/{len(first)}")
    lines.append(f"\n## 판정 (PROGRESS.md 11/26 규칙, 사망 판 R1~R3 갈림 판단, 탐색용): {verdict.get('판정', '-')}")
    out = "\n".join(lines)
    print(out)
    (OUT / "summary.txt").write_text(out + "\n", encoding="utf-8")
    (OUT / "verdict.json").write_text(json.dumps(verdict, ensure_ascii=False, indent=1), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=("run", "summary"))
    parser.add_argument("--workers", type=int, default=15)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    if args.cmd == "run":
        cmd_run(args.workers, args.limit)
    else:
        cmd_summary()


if __name__ == "__main__":
    main()
