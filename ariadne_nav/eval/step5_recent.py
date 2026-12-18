"""Step 5 최근 이동 기록 짧은 실험 (11/24). 학습은 `rl/train.py --config ppo_split_recent --init-pad-new-inputs`로 한다.

E = B(추출기 분리형) + 후보 특징에 최근 이동 기록 2개 (CLAUDE.md 9장). 판정 규칙은 PROGRESS.md 11/24에 먼저 적었다.

쓰는 판: 검증 판(2000000~2000099)과, 11/25 사용자가 허락한 비교 전용 판(2000100~2000199, `--role compare`).
합격 판정용 판(2000200~)과 시험 판(900000번대, 910000번대)은 쓰지 않는다.

B와 Greedy도 같은 기록기로 다시 돌려 맴돌기 지표를 같은 정의로 센다. 예전 기록이 있으면 끝과 틱이 같아야 한다
(`reproduced` 열). 검증 판은 outputs/step5_split/val_episodes.csv(B·Greedy), 비교 전용 판은 11/11 기록(Greedy)과 맞춘다.

판정 (PROGRESS.md에 먼저 적음)
- 검증 판: 결정적 E 대 B 방향 판정 (11/24). 결과는 "확인 안 됨"이고 그대로 둔다.
- 비교 전용 판: 확률대로 E 대 B, E 대 Greedy 성공 짝 비교의 95% 구간 하한 (11/25).

실행 (PC):
  python -m ariadne_nav.eval.step5_recent eval                   # 검증 판 300판, 방법마다 결정적·확률대로
  python -m ariadne_nav.eval.step5_recent eval --role compare    # 비교 전용 판 300판
  python -m ariadne_nav.eval.step5_recent summary [--role compare]

결과: outputs/step5_recent/ (검증 판은 val_*, 비교 전용 판은 compare_*). 학습 저장본은 읽기만 한다.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from ariadne_nav.config import load_config
from ariadne_nav.eval import step5_diag
from ariadne_nav.eval.report import Paired, wilson
from ariadne_nav.eval.runner import make_agent, play
from ariadne_nav.eval.step5_diag import NAMES, _factory, _sample_key, boards, read_rows, run_pool, write_rows
from ariadne_nav.rl.settings import load_rl_config

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "step5_recent"
# 판 종류마다 (파일 앞 이름, 예전 기록). 예전 기록에서 같은 이름의 방법만 맞춰 본다.
ROLES = {
    "validation": ("val", ROOT / "outputs" / "step5_split" / "val_episodes.csv"),
    "compare": ("compare", ROOT / "outputs" / "step5_diag" / "ppo_path_risk_seed0" / "criteria_episodes.csv"),
}
B_RUN = ROOT / "outputs" / "rl" / "split_B_separate_seed0"
E_RUN = ROOT / "outputs" / "rl" / "split_E_recent_seed0"
# (방법 이름, 저장본, 관측 설정, 확률대로 뽑나). 이름은 step5_split의 기록과 같게 둔다.
METHODS = (
    ("ppo@B_final_det", B_RUN / "final.zip", "ppo_path_risk", False),
    ("ppo@E_final_det", E_RUN / "final.zip", "ppo_split_recent", False),
    ("greedy", None, "ppo_path_risk", False),
    ("ppo@B_final_sample", B_RUN / "final.zip", "ppo_path_risk", True),
    ("ppo@E_final_sample", E_RUN / "final.zip", "ppo_split_recent", True),
)
# 맴돌기 규칙 (11/21 scripts/loop_branch.py와 같은 값)
LAG = (2, 6)
NEAR = 1
TIGHT = 10


class Recorder:
    """판단마다 (틱, 내 칸, 목표까지 시간)을 적고 고르는 일은 안의 에이전트에 맡긴다."""

    def __init__(self, inner):
        self.inner = inner
        self.history: list[tuple[int, tuple[int, int], float]] = []

    def begin(self, key: int) -> None:
        if hasattr(self.inner, "begin"):
            self.inner.begin(key)

    def act(self, obs: dict[str, np.ndarray], info: dict[str, Any]) -> int:
        pos = (int(info["view"].pos[0]), int(info["view"].pos[1]))
        self.history.append((int(info["t"]), pos, float(info["to_goal"][pos])))
        return self.inner.act(obs, info)


def loop_flags(history: list[tuple[int, tuple[int, int], float]]) -> list[bool]:
    """판단 k가 맴돌기 규칙에 걸리나: 2~6번 전 판단 j 중 P_j가 P_k에서 1칸 안이고 D_k ≥ D_j인 것이 있다."""
    flags = []
    for k, (_, pos, left) in enumerate(history):
        hit = False
        for lag in range(LAG[0], LAG[1] + 1):
            if k - lag < 0:
                break
            _, p, d = history[k - lag]
            if max(abs(p[0] - pos[0]), abs(p[1] - pos[1])) <= NEAR and left >= d:
                hit = True
                break
        flags.append(hit)
    return flags


def _episode(task: tuple) -> dict[str, Any]:
    method, scenario, seed, verdict, overrides = task
    if method.startswith("ppo"):
        inner = step5_diag._AGENT
    else:
        inner = make_agent(method, load_config(scenario, overrides), seed)
    agent = Recorder(inner)
    agent.begin(_sample_key(scenario, seed))
    cells: list[tuple[int, int]] = []
    started = time.perf_counter()
    episode, env, _ = play(scenario, "ppo" if method.startswith("ppo") else method, seed, overrides,
                           on_tick=lambda w: cells.append(w.pos), agent=agent, world_factory=_factory(verdict))
    flags = loop_flags(agent.history)
    first = next((i for i, f in enumerate(flags) if f), None)
    half = cells[len(cells) // 2:]
    return {
        "method": method, "scenario": scenario, "seed": seed, "outcome": episode.outcome.name, "ticks": episode.ticks,
        "hp": round(episode.hp, 2), "decisions": episode.decisions, "killer": episode.killer or "",
        "loop_decisions": int(sum(flags)), "loop_share": round(sum(flags) / max(len(flags), 1), 4),
        "loop_detected": first is not None,
        "loop_onset_frac": round(agent.history[first][0] / env.world.max_ticks, 3) if first is not None else "",
        "half_cells": len(set(half)), "seconds": round(time.perf_counter() - started, 2),
    }


def _old_records(role: str) -> dict[tuple[str, str, int], tuple[str, int]]:
    _, path = ROLES[role]
    # 11/11 기록에는 판 종류 열(boards)이 있다. 그 판 종류의 줄만 쓴다.
    rows = [r for r in read_rows(path) if r.get("boards", role) == role]
    return {(r["method"], r["scenario"], int(r["seed"])): (r["outcome"], int(r["ticks"])) for r in rows}


def cmd_eval(workers: int, limit: int | None, role: str = "validation") -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    prefix, _ = ROLES[role]
    path = OUT / f"{prefix}_episodes.csv"
    done = Counter(r["method"] for r in read_rows(path))
    old = _old_records(role)
    for method, model, config, sampled in METHODS:
        if model is not None and not model.exists():
            print(f"{method}: 저장본이 없어 건너뜁니다 ({model})")
            continue
        cfg = load_rl_config(config)
        base = boards(cfg, limit, role=role)
        if done.get(method, 0) == len(base):
            continue
        if done.get(method, 0):
            raise ValueError(f"{method}: 일부만 기록돼 있습니다. 그 줄을 지우고 다시 돌리세요")
        started = time.perf_counter()
        rows = run_pool([(method, s, seed, v, cfg["overrides"]) for s, seed, v in base], _episode, model, workers, sampled=sampled)
        mismatch = 0
        for row in rows:
            row["model"] = str(model) if model else ""
            row["config"] = config
            row["boards"] = role
            before = old.get((method, row["scenario"], row["seed"]))
            row["reproduced"] = "" if before is None else before == (row["outcome"], row["ticks"])
            mismatch += before is not None and before != (row["outcome"], row["ticks"])
        write_rows(path, rows, append=True)
        rate = np.mean([r["outcome"] == "SUCCESS" for r in rows])
        print(f"{method}: {rate:.1%} ({time.perf_counter() - started:.0f}초)"
              + (f", 예전 기록과 다른 판 {mismatch}" if mismatch else ""), flush=True)
        if mismatch:
            raise SystemExit(f"{method}: 예전 평가와 결과가 다른 판이 {mismatch}개입니다. 멈추고 확인합니다")
    cmd_summary(role)


# 요약 ---------------------------------------------------------------------------------


def _by(rows: list[dict[str, str]], method: str) -> dict[tuple[str, int], dict[str, str]]:
    return {(r["scenario"], int(r["seed"])): r for r in rows if r["method"] == method}


def _paired(a: dict, b: dict, good) -> Paired:
    if set(a) != set(b):
        raise ValueError("두 방법의 판이 다릅니다")
    wins = sum(good(a[k]) and not good(b[k]) for k in a)
    losses = sum(good(b[k]) and not good(a[k]) for k in a)
    return Paired(wins, losses, len(a))


def _rates(rows: list[dict[str, str]]) -> dict[str, Any]:
    n = max(len(rows), 1)
    timeouts = [r for r in rows if r["outcome"] == "TIMEOUT"]
    return {
        "boards": len(rows),
        "success": sum(r["outcome"] == "SUCCESS" for r in rows),
        "death": sum(r["outcome"].startswith("DEAD") for r in rows),
        "timeout": len(timeouts),
        "loop_share": float(np.mean([float(r["loop_share"]) for r in rows])) if rows else float("nan"),
        "loop_boards": sum(r["loop_detected"] == "True" for r in rows),
        "tight_timeouts": sum(int(r["half_cells"]) <= TIGHT for r in timeouts),
        "decisions": float(np.mean([int(r["decisions"]) for r in rows])) if rows else float("nan"),
        "n": n,
    }


def cmd_summary(role: str = "validation") -> None:
    prefix, _ = ROLES[role]
    rows = read_rows(OUT / f"{prefix}_episodes.csv")
    if not rows:
        raise SystemExit("평가 기록이 없습니다. eval을 먼저 돌리세요")
    methods = list(dict.fromkeys(r["method"] for r in rows))
    scenarios = list(dict.fromkeys(r["scenario"] for r in rows))
    lines: list[str] = []
    table = []
    for m in methods:
        mine = [r for r in rows if r["method"] == m]
        bad = sum(r["reproduced"] == "False" for r in mine)
        for scope in ("all", *scenarios):
            sub = mine if scope == "all" else [r for r in mine if r["scenario"] == scope]
            t = {"method": m, "scenario": scope, **_rates(sub)}
            lo, hi = wilson(t["success"], t["n"])
            t.update(success_lo=lo, success_hi=hi, not_reproduced=bad if scope == "all" else "")
            table.append(t)
    write_rows(OUT / f"{prefix}_summary.csv", table)
    for t in table:
        name = "전체" if t["scenario"] == "all" else NAMES.get(t["scenario"], t["scenario"])
        n = t["n"]
        lines.append(
            f"{t['method']:>20s} {name:6s}: 성공 {t['success'] / n:.1%} 사망 {t['death'] / n:.1%} 시간 초과 {t['timeout'] / n:.1%} | "
            f"맴돌기 판단 비율 {t['loop_share']:.1%}, 맴돌기 감지 판 {t['loop_boards']}, 좁게 맴돈 시간 초과 {t['tight_timeouts']}, "
            f"판단 수 {t['decisions']:.1f}" + (f" | 예전 기록과 다름 {t['not_reproduced']}" if t["not_reproduced"] else ""))

    pairs = []
    checks = (
        ("성공", lambda r: r["outcome"] == "SUCCESS"),
        ("사망 안 함", lambda r: not r["outcome"].startswith("DEAD")),
        ("시간 초과 안 함", lambda r: r["outcome"] != "TIMEOUT"),
    )
    for first, second in (("ppo@E_final_det", "ppo@B_final_det"), ("ppo@E_final_sample", "ppo@B_final_sample"),
                          ("ppo@E_final_det", "greedy"), ("ppo@E_final_sample", "greedy"), ("ppo@B_final_det", "greedy")):
        if first not in methods or second not in methods:
            continue
        a, b = _by(rows, first), _by(rows, second)
        for scope in ("all", *scenarios):
            keys = [k for k in a if scope == "all" or k[0] == scope]
            for label, good in checks:
                p = _paired({k: a[k] for k in keys}, {k: b[k] for k in keys}, good)
                lo, hi = p.interval
                pairs.append({"first": first, "second": second, "scenario": scope, "measure": label, "wins": p.wins,
                              "losses": p.losses, "total": p.total, "difference": p.difference, "ci_low": lo, "ci_high": hi,
                              "p": p.p_value})
    write_rows(OUT / f"{prefix}_pairs.csv", pairs)
    lines.append("")
    for p in pairs:
        if p["scenario"] != "all" and p["measure"] != "성공":
            continue
        name = "전체" if p["scenario"] == "all" else NAMES.get(p["scenario"], p["scenario"])
        lines.append(f"{p['first']} 대 {p['second']} {name} {p['measure']}: {p['difference']:+.1%} "
                     f"[{p['ci_low']:+.1%}, {p['ci_high']:+.1%}] {p['wins']}:{p['losses']} p={p['p']:.3f}")

    if role == "validation":
        verdict = judge(rows)
        title = "방향 판정 (PROGRESS.md 11/24 규칙, 결정적 300판, E 대 B):"
        names = ("verdict.json", "summary.txt")
    else:
        verdict = judge_sampled(pairs)
        title = "확률대로 판정 (PROGRESS.md 11/25 규칙, 비교 전용 판 300판, 성공 짝 비교). 결정적 11/24 판정은 그대로:"
        names = (f"{prefix}_verdict.json", f"{prefix}_summary.txt")
    if verdict:
        lines += ["", title]
        lines += [f"  {k}: {v}" for k, v in verdict.items()]
        (OUT / names[0]).write_text(json.dumps(verdict, ensure_ascii=False, indent=1), encoding="utf-8")
    text = "\n".join(lines)
    (OUT / names[1]).write_text(text + "\n", encoding="utf-8")
    print(text)


def judge(rows: list[dict[str, str]]) -> dict[str, Any]:
    e = [r for r in rows if r["method"] == "ppo@E_final_det"]
    b = [r for r in rows if r["method"] == "ppo@B_final_det"]
    if not e or not b:
        return {}
    re_, rb = _rates(e), _rates(b)
    out = {
        "1 시간 초과가 줄었나": f"{rb['timeout']} → {re_['timeout']} ({'예' if re_['timeout'] < rb['timeout'] else '아니오'})",
        "2 맴돌기 판단 비율이 줄었나": f"{rb['loop_share']:.1%} → {re_['loop_share']:.1%} ({'예' if re_['loop_share'] < rb['loop_share'] else '아니오'})",
        "3 성공이 늘었나": f"{rb['success']} → {re_['success']} ({'예' if re_['success'] > rb['success'] else '아니오'})",
        "4 사망이 늘지 않았나": f"{rb['death']} → {re_['death']} ({'예' if re_['death'] <= rb['death'] else '아니오'})",
    }
    ok = (re_["timeout"] < rb["timeout"] and re_["loop_share"] < rb["loop_share"]
          and re_["success"] > rb["success"] and re_["death"] <= rb["death"])
    out["판정"] = "방향이 확인됨 (300만 판단 검토를 제안)" if ok else "확인 안 됨"
    return out


def judge_sampled(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    """비교 전용 판 판정 (11/25): 확률대로 E 대 B, E 대 Greedy의 전체 성공 짝 비교에서 95% 구간 하한이 0보다 큰가."""

    def find(second: str) -> dict[str, Any] | None:
        return next((p for p in pairs if p["first"] == "ppo@E_final_sample" and p["second"] == second
                     and p["scenario"] == "all" and p["measure"] == "성공"), None)

    vs_b, vs_g = find("ppo@B_final_sample"), find("greedy")
    if vs_b is None or vs_g is None:
        return {}
    ok_b, ok_g = vs_b["ci_low"] > 0, vs_g["ci_low"] > 0

    def show(p: dict[str, Any], ok: bool) -> str:
        return (f"{p['difference']:+.1%} [{p['ci_low']:+.1%}, {p['ci_high']:+.1%}] {p['wins']}:{p['losses']} "
                f"p={p['p']:.3f} ({'예' if ok else '아니오'})")

    out = {"1 E가 B보다 낫나 (확률대로)": show(vs_b, ok_b), "2 E가 Greedy보다 낫나 (확률대로)": show(vs_g, ok_g)}
    if ok_b and ok_g:
        out["판정"] = "비교 전용 판에서도 확률대로 E가 B와 Greedy보다 낫다"
    elif ok_b:
        out["판정"] = "B보다 나은 것만 확인됨"
    else:
        out["판정"] = "확인 안 됨"
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("eval", "summary"))
    parser.add_argument("--role", choices=tuple(ROLES), default="validation",
                        help="validation: 검증 판, compare: 비교 전용 판 (11/25 사용자 허락)")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="eval: 시험 삼아 시나리오마다 앞의 몇 판만")
    args = parser.parse_args()
    workers = args.workers or max(1, (os.cpu_count() or 2) - 1)
    if args.command == "eval":
        cmd_eval(workers, args.limit, args.role)
    else:
        cmd_summary(args.role)


if __name__ == "__main__":
    main()
