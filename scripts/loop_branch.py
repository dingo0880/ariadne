"""맴돌기 시점에서 한 번만 2순위 후보를 고르면 도착하는지 본다 (11/21 사용자 지시, 검증 판만, 재학습 없음).

B(추출기 분리형)의 결정적 정책으로 검증 판을 돈다. 판단마다 내 칸과 목표까지 시간(지형 기준, info["to_goal"],
공개 정보)을 적고, 아래 조건을 처음 만족하는 판단을 맴돌기 시작으로 본다 (규칙은 PROGRESS.md 11/21에 먼저 적었다).
  2~6번 전 판단의 칸 중 지금 칸과 같거나 맞닿은 칸이 있고, 그때보다 목표까지 시간이 줄지 않았다.
그 판단에서
  가: B의 1순위(결정적 행동)를 그대로 둔다. 원래 평가(outputs/step5_split/val_episodes.csv)와 같은 결과여야 한다.
  나: 마스크가 허용한 후보 중 확률 2순위를 한 번만 고르고, 그 뒤는 B의 1순위로 끝까지 간다.
맴돌기 시작 시점의 상태가 이미 막다른 상태였는지(신이 남은 시간 안에 목표까지 살아갈 길을 못 찾음)도 잰다.

  python scripts/loop_branch.py run [--workers 8] [--limit N]
  python scripts/loop_branch.py summary
결과: outputs/step5_loop_branch/
"""

from __future__ import annotations

import argparse
import csv
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from ariadne_nav.core.solver import Solver, State
from ariadne_nav.eval.runner import play
from ariadne_nav.eval.step5_diag import _factory, boards, read_rows, write_rows
from ariadne_nav.rl import board_cache
from ariadne_nav.rl.settings import load_rl_config

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "step5_loop_branch"
MODEL = ROOT / "outputs" / "rl" / "split_B_separate_seed0" / "final.zip"
METHOD = "ppo@B_final_det"  # val_episodes.csv에서 원래 결과를 찾는 이름
CONFIG = "ppo_path_risk"  # 관측 설정. 평가(eval/step5_split.py)와 같다
LAG = (2, 6)  # 몇 번 전 판단까지 보나 (바로 앞 판단은 뺀다)
NEAR = 1  # 같은 칸 또는 맞닿은 칸 (가로·세로·대각 1칸)
TIGHT = 10  # 뒤 절반에서 밟은 다른 칸이 이 이하면 "좁게 맴돎" (scripts/loop_check.py 보고서와 같은 값)
SCENARIO_ORDER = ("radiation", "retreat", "cqb")

_MODEL = None


def _init(model: str) -> None:
    global _MODEL
    import torch
    from sb3_contrib import MaskablePPO

    torch.set_num_threads(1)
    _MODEL = MaskablePPO.load(model, device="cpu", n_steps=1, n_envs=1)
    _MODEL.policy.set_training_mode(False)


def _state(world) -> State:
    return State(world.t, world.pos, world.hp, world.budget, world.path[0] if world.path else None)


class LoopAgent:
    """B의 결정적 정책. 맴돌기를 처음 감지한 판단에서만 다르게 고른다.

    branch=None: 1순위 그대로 (가). "second": 허용 후보 중 확률 2순위 (나, 사용자 지시).
    "diverge": 확률 순서대로 보며 다음 replan틱 동안 걸을 칸이 1순위의 길과 다른 첫 후보 (나′, 내가 더한 탐색용 변형).
    """

    def __init__(self, model, branch: str | None, replan: int = 8):
        self.model = model
        self.branch = branch
        self.replan = replan
        self.history: list[tuple[tuple[int, int], float]] = []
        self.world = None
        self.onset: dict[str, Any] | None = None
        self.again: dict[str, Any] | None = None  # 갈린 뒤 다시 감지된 첫 판단

    def see(self, world) -> None:
        self.world = world

    def _probs(self, obs: dict[str, np.ndarray], mask: np.ndarray) -> np.ndarray:
        import torch

        with torch.no_grad():
            obs_t, _ = self.model.policy.obs_to_tensor(obs)
            dist = self.model.policy.get_distribution(obs_t, action_masks=mask[None])
            return dist.distribution.probs[0].cpu().numpy().astype(np.float64)

    def _looping(self, pos: tuple[int, int], left: float) -> int | None:
        """조건에 맞는 가장 가까운 앞 판단이 몇 번 전인지. 없으면 None."""
        k = len(self.history)
        for lag in range(LAG[0], LAG[1] + 1):
            if k - lag < 0:
                break
            p, d = self.history[k - lag]
            if max(abs(p[0] - pos[0]), abs(p[1] - pos[1])) <= NEAR and left >= d:
                return lag
        return None

    def act(self, obs: dict[str, np.ndarray], info: dict[str, Any]) -> int:
        pos = (int(info["view"].pos[0]), int(info["view"].pos[1]))
        left = float(info["to_goal"][pos])
        mask = np.asarray(info["action_mask"], dtype=bool)
        first, _ = self.model.predict(obs, action_masks=mask, deterministic=True)
        first = int(first)
        lag = self._looping(pos, left)
        k = len(self.history)
        self.history.append((pos, left))
        if lag is None:
            return first
        if self.onset is None:
            p = self._probs(obs, mask)
            ranked = [int(a) for a in np.argsort(-np.where(mask, p, -1.0), kind="stable")[: int(mask.sum())]]
            second = ranked[1] if len(ranked) > 1 else None
            cells = info["candidates"]
            self.onset = {
                "k": k, "t": int(info["t"]), "lag": lag, "pos": pos, "to_goal": left, "allowed": int(mask.sum()),
                "first": first, "first_is_top": ranked[0] == first, "p_first": float(p[first]),
                "second": second, "p_second": float(p[second]) if second is not None else "",
                "first_cell": tuple(int(x) for x in cells[first]),
                "second_cell": tuple(int(x) for x in cells[second]) if second is not None else "",
                "state": _state(self.world),
            }
            taken = first
            if self.branch == "second" and second is not None:
                taken = second
            elif self.branch == "diverge":
                taken, rank = self._diverging(info, ranked, first)
                self.onset["rank"] = rank
            self.onset["taken"] = taken
            return taken
        if self.again is None and self.branch and self.onset["taken"] != self.onset["first"]:
            self.again = {"k": k, "t": int(info["t"]), "after": k - self.onset["k"]}
        return first

    def _diverging(self, info: dict[str, Any], ranked: list[int], first: int) -> tuple[int, int | str]:
        """다음 replan틱 동안 걸을 칸(경로 앞 replan칸)이 1순위와 다른 첫 후보와 그 순위. 없으면 1순위."""
        from ariadne_nav.core.pathing import plan_path

        w = self.world
        risk = info["view"].risk_map()
        cells = info["candidates"]

        def head(a: int) -> list[tuple[int, int]]:
            target = (int(cells[a][0]), int(cells[a][1]))
            return [tuple(c) for c in plan_path(info["move_cost"], w.pos, target, risk, w.risk_weight, info["graph"])[: self.replan]]

        base = head(first)
        for rank, a in enumerate(ranked[1:], 2):
            if head(a) != base:
                return a, rank
        return first, ""


def _half_cells(trace: list[State]) -> int:
    half = [s.pos for s in trace[len(trace) // 2:]]
    return len(set(half))


def run_board(task: tuple) -> dict[str, Any]:
    scenario, seed, verdict, overrides, expect = task
    started = time.perf_counter()
    a = LoopAgent(_MODEL, branch=None)
    ep_a, env_a, trace_a = play(scenario, "ppo", seed, overrides, on_tick=a.see, agent=a, world_factory=_factory(verdict))
    row: dict[str, Any] = {
        "scenario": scenario, "seed": seed, "orig_outcome": expect[0], "orig_ticks": expect[1],
        "a_outcome": ep_a.outcome.name, "a_ticks": ep_a.ticks, "a_killer": ep_a.killer or "",
        "reproduced": (ep_a.outcome.name, ep_a.ticks) == expect, "max_ticks": env_a.world.max_ticks,
        "a_decisions": ep_a.decisions, "a_half_cells": _half_cells(trace_a), "detected": a.onset is not None,
    }
    if a.onset is None:
        row["seconds"] = round(time.perf_counter() - started, 1)
        return row
    o = a.onset
    row.update({
        "onset_k": o["k"], "onset_t": o["t"], "onset_frac": round(o["t"] / env_a.world.max_ticks, 3), "onset_lag": o["lag"],
        "onset_pos": f"{o['pos'][0]},{o['pos'][1]}", "onset_to_goal": round(o["to_goal"], 2), "allowed": o["allowed"],
        "first": o["first"], "first_is_top": o["first_is_top"], "p_first": round(o["p_first"], 4),
        "second": "" if o["second"] is None else o["second"], "p_second": "" if o["p_second"] == "" else round(o["p_second"], 4),
        "second_is_goal": o["second"] == 0, "first_is_goal": o["first"] == 0,
        "same_cell": o["second_cell"] == o["first_cell"],
    })
    # 맴돌기 시작 시점에 이미 막다른 상태였나 (숨은 정보까지 아는 신의 판정. 평가에만 쓴다)
    fresh = board_cache.ReplayWorld(env_a.cfg, seed, verdict)
    solver = Solver(fresh.board, fresh.zone, fresh.layers, fresh.max_ticks, fresh.mode, fresh.goal, fresh.graph)
    t0 = time.perf_counter()
    row["onset_solvable"] = bool(solver.solvable(o["state"]))
    row["solve_seconds"] = round(time.perf_counter() - t0, 1)
    pos_a = [s.pos for s in trace_a]
    for tag, mode in (("b", "second"), ("c", "diverge")):
        if mode == "second" and o["second"] is None:
            continue
        x = LoopAgent(_MODEL, branch=mode, replan=int(env_a.cfg["action"]["replan_every"]))
        ep_x, _, trace_x = play(scenario, "ppo", seed, overrides, on_tick=x.see, agent=x, world_factory=_factory(verdict))
        # 갈리기 전까지는 가와 똑같아야 한다 (결정적 정책, 같은 판)
        same_prefix = x.onset is not None and (x.onset["k"], x.onset["t"], x.onset["pos"]) == (o["k"], o["t"], o["pos"])
        pos_x = [s.pos for s in trace_x]
        differ = [i for i, (p, q) in enumerate(zip(pos_a, pos_x)) if p != q] + list(range(min(len(pos_a), len(pos_x)), max(len(pos_a), len(pos_x))))
        row.update({
            f"{tag}_taken": x.onset["taken"] if x.onset else "", f"{tag}_branched": bool(x.onset and x.onset["taken"] != o["first"]),
            f"{tag}_same_prefix": same_prefix, f"{tag}_outcome": ep_x.outcome.name, f"{tag}_ticks": ep_x.ticks,
            f"{tag}_killer": ep_x.killer or "", f"{tag}_decisions": ep_x.decisions, f"{tag}_half_cells": _half_cells(trace_x),
            # 실제로 위치가 갈라졌나 (같은 후보가 아니어도 걷는 길이 같으면 갈라지지 않는다)
            f"{tag}_diverged": bool(differ), f"{tag}_diff_ticks": len(differ),
            f"{tag}_again": x.again is not None, f"{tag}_again_after": "" if x.again is None else x.again["after"],
        })
        if mode == "diverge":
            row["c_rank"] = x.onset.get("rank", "") if x.onset else ""
    row["seconds"] = round(time.perf_counter() - started, 1)
    return row


def cmd_run(workers: int, limit: int | None) -> None:
    cfg = load_rl_config(CONFIG)
    orig = {(r["scenario"], int(r["seed"])): (r["outcome"], int(r["ticks"]))
            for r in read_rows(ROOT / "outputs" / "step5_split" / "val_episodes.csv") if r["method"] == METHOD}
    base = boards(cfg, limit, role="validation")
    # 원래 시간 초과 판을 먼저 (막다른 상태 판정이 오래 걸릴 수 있다)
    base.sort(key=lambda x: (orig[(x[0], x[1])][0] != "TIMEOUT", SCENARIO_ORDER.index(x[0]), x[1]))
    tasks = [(s, seed, v, cfg["overrides"], orig[(s, seed)]) for s, seed, v in base]
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "episodes.csv"
    if path.exists():
        path.unlink()
    started = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(str(MODEL),)) as pool:
        for i, row in enumerate(pool.map(run_board, tasks, chunksize=1), 1):
            rows.append(row)
            if i % 25 == 0 or i == len(tasks):
                print(f"{i}/{len(tasks)} 판, {(time.perf_counter() - started) / 60:.1f}분", flush=True)
    # 열 이름을 모든 줄에서 모은다 (감지 안 된 판은 열이 적다)
    write_rows(path, rows)
    bad = [r for r in rows if not r["reproduced"]]
    print(f"재현 안 된 판 {len(bad)}개: {[(r['scenario'], r['seed']) for r in bad]}")
    cmd_summary()


def _count(rows: list[dict[str, str]], key: str) -> str:
    c = Counter(r[key] for r in rows)
    return ", ".join(f"{k} {v}" for k, v in sorted(c.items()))


def _arm(lines: list[str], det: list[dict[str, str]], tag: str, name: str) -> None:
    """한 갈래(나 또는 나′)의 결과. 감지된 판 중 그 갈래를 돌린 판만 센다."""
    ran = [r for r in det if r.get(f"{tag}_outcome")]
    moved = [r for r in ran if r[f"{tag}_diverged"] == "True"]
    lines.append(f"\n### {name}: 돌린 판 {len(ran)}, 다른 후보를 고른 판 {sum(r[f'{tag}_branched'] == 'True' for r in ran)}, "
                 f"실제로 위치가 갈라진 판 {len(moved)}")
    for label, grp0 in (("돌린 판 전체", ran), ("위치가 갈라진 판만", moved)):
        lines.append(f"- {label} ({len(grp0)}판)")
        for o in sorted({r["orig_outcome"] for r in grp0}):
            grp = [r for r in grp0 if r["orig_outcome"] == o]
            lines.append(f"  - 원래 {o} {len(grp)}판 → {_count(grp, f'{tag}_outcome')}")
            for sol in ("True", "False"):
                part = [r for r in grp if r["onset_solvable"] == sol]
                if part:
                    what = "살 길 있음" if sol == "True" else "이미 막다른 상태"
                    lines.append(f"    - 감지 시점 {what} {len(part)}판 → {_count(part, f'{tag}_outcome')}")
        a_s = sum(r["a_outcome"] == "SUCCESS" for r in grp0)
        x_s = sum(r[f"{tag}_outcome"] == "SUCCESS" for r in grp0)
        a_d = sum(r["a_outcome"].startswith("DEAD") for r in grp0)
        x_d = sum(r[f"{tag}_outcome"].startswith("DEAD") for r in grp0)
        a_t = sum(r["a_outcome"] == "TIMEOUT" for r in grp0)
        x_t = sum(r[f"{tag}_outcome"] == "TIMEOUT" for r in grp0)
        lines.append(f"  - 합: 성공 {a_s} → {x_s}, 사망 {a_d} → {x_d}, 시간 초과 {a_t} → {x_t}")
    to = [r for r in ran if r["orig_outcome"] == "TIMEOUT"]
    if to:
        lines.append(f"- 원래 시간 초과 판: 다시 감지 {sum(r[f'{tag}_again'] == 'True' for r in to)}/{len(to)}, "
                     f"좁게 맴돎 가 {sum(int(r['a_half_cells']) <= TIGHT for r in to)} → {sum(int(r[f'{tag}_half_cells']) <= TIGHT for r in to)}")
    bad = [r for r in ran if r["onset_solvable"] == "False" and r[f"{tag}_outcome"] == "SUCCESS"]
    if bad:
        lines.append(f"- **모순: 감지 시점에 막다른 상태인데 성공한 판 {[(r['scenario'], r['seed']) for r in bad]}**")
    prefix = [r for r in ran if r[f"{tag}_same_prefix"] != "True"]
    if prefix:
        lines.append(f"- **갈리기 전이 가와 다른 판 {[(r['scenario'], r['seed']) for r in prefix]}**")
    still = [r for r in ran if r[f"{tag}_diverged"] != "True" and r[f"{tag}_outcome"] != r["a_outcome"]]
    if still:
        lines.append(f"- **위치가 같은데 결과가 다른 판 {[(r['scenario'], r['seed']) for r in still]}**")


def cmd_summary() -> None:
    rows = read_rows(OUT / "episodes.csv")
    lines = [f"판 {len(rows)}개, 원래 평가와 같은 결과 {sum(r['reproduced'] == 'True' for r in rows)}개"]
    for scen in SCENARIO_ORDER + ("all",):
        sub = [r for r in rows if scen == "all" or r["scenario"] == scen]
        if not sub:
            continue
        lines.append(f"\n## {scen} ({len(sub)}판)")
        det = [r for r in sub if r["detected"] == "True"]
        lines.append(f"감지된 판 {len(det)} / {len(sub)}. 원래 결과별: "
                     + ", ".join(f"{o} {sum(r['orig_outcome'] == o for r in det)}/{sum(r['orig_outcome'] == o for r in sub)}"
                                 for o in sorted({r['orig_outcome'] for r in sub})))
        to = [r for r in det if r["orig_outcome"] == "TIMEOUT"]
        if to:
            lines.append(f"원래 시간 초과 판(감지됨) {len(to)}: 감지 시점 살 길 있음 {sum(r['onset_solvable'] == 'True' for r in to)}, "
                         f"이미 막다른 상태 {sum(r['onset_solvable'] == 'False' for r in to)}, "
                         f"감지 시점(판 시간 대비) 중앙값 {np.median([float(r['onset_frac']) for r in to]):.2f}, "
                         f"가 좁게 맴돎 {sum(int(r['a_half_cells']) <= TIGHT for r in to)}")
        _arm(lines, det, "b", "나 (2순위 한 번, 사용자 지시)")
        _arm(lines, det, "c", "나′ (걷는 길이 다른 첫 후보 한 번, 탐색용 변형)")
    text = "\n".join(lines)
    print(text)
    (OUT / "summary.txt").write_text(text + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=("run", "summary"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    if args.cmd == "run":
        cmd_run(args.workers, args.limit)
    else:
        cmd_summary()


if __name__ == "__main__":
    main()
