"""마지막 갈림에서 한 번만 규칙으로 고르기 (11/26 사용자 지시). B, 방사능 검증 판, 재학습 없음, 탐색용.

첫 피해 진단(scripts/first_damage_check.py)에서 B가 죽은 판마다 고른 마지막 갈림 판단(살아갈 후보와 아닌 후보가
함께 있는 마지막 판단) 62개를 쓴다. 그 판단에서 미리 정한 '길 위험 합 최소' 규칙(같으면 목표 쪽 전진이 큰 것,
그다음 번호)으로 한 번만 고르고, 그 뒤는 같은 B 저장본이 결정적으로 끝까지 간다. 계획은 PROGRESS.md 11/26.

확인: 갈라지기 전까지 B의 행동과 규칙 후보가 첫 피해 진단의 기록과 같아야 한다.
"마지막 갈림"은 사후에만 알 수 있고 62건은 모두 원래 사망한 판이다. 실제 운용 시점의 개입 효과가 아니다.

  python scripts/last_split_check.py run [--workers 15]
  python scripts/last_split_check.py summary
결과: outputs/step5_last_split/
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import first_damage_check as fd  # noqa: E402

from ariadne_nav.env.ariadne_env import AriadneEnv  # noqa: E402
from ariadne_nav.eval.step5_diag import _factory, boards, read_rows, write_rows  # noqa: E402
from ariadne_nav.rl.settings import load_rl_config  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "outputs" / "step5_first_damage"
OUT = ROOT / "outputs" / "step5_last_split"
GROUPS = {
    "missed": "B는 놓치고 규칙은 살 길을 남김",
    "both": "B의 후보도 살 길이 남았고 규칙은 다른 후보",
    "rule_dead": "규칙이 다른 후보지만 살 길을 남기지 못함",
    "same": "규칙이 B와 같은 후보",
}
ENDS = {"SUCCESS": "성공", "DEAD_HAZARD": "사망", "TIMEOUT": "시간 초과"}


def last_splits() -> list[dict[str, str]]:
    """첫 피해 진단의 요약과 같은 방법으로 사망 판마다 마지막 갈림 판단을 고른다."""
    eps = read_rows(SRC / "episodes.csv")
    decs = read_rows(SRC / "decisions.csv")
    out = []
    for e in eps:
        if e["outcome"] != "DEAD_HAZARD" or e["t1"] == "":
            continue
        mine = sorted((d for d in decs if (d["seed"], d["board"]) == (e["seed"], e["board"])), key=lambda d: int(d["t"]))
        cut = next((i for i, d in enumerate(mine) if int(d["n_surv"]) == 0), len(mine))
        split = [d for d in mine[:cut] if 0 < int(d["n_surv"]) < int(d["allowed"])]
        if split:
            out.append(split[-1])
    return out


def group_of(d: dict[str, str]) -> str:
    if d["rule_action"] == d["B_action"]:
        return "same"
    if d["rule_surv"] != "True":
        return "rule_dead"
    return "missed" if d["B_surv"] != "True" else "both"


def _positions(seed: int, board: int, verdict) -> list[tuple[int, int]]:
    """바꾸지 않은 B의 틱별 칸 (보조: 바꾼 뒤 실제 이동이 갈라졌는지 보려고)."""
    agent = fd._agent(seed)
    env = AriadneEnv(fd.SCENARIO, load_rl_config(fd.CONFIG)["overrides"])
    env.world_factory = _factory(verdict)
    pos: list[tuple[int, int]] = []
    env.on_tick = lambda w: pos.append(tuple(int(x) for x in w.pos))
    obs, info = env.reset(seed=board)
    pos.insert(0, tuple(int(x) for x in env.world.pos))
    done = False
    while not done:
        obs, _, done, _, info = env.step(int(agent.act(obs, info)))
    return pos


def run_case(task: tuple) -> dict[str, Any]:
    case, verdict, cell = task
    seed, board, t_fork = int(case["seed"]), int(case["board"]), int(case["t"])
    started = time.perf_counter()
    agent = fd._agent(seed)
    env = AriadneEnv(fd.SCENARIO, load_rl_config(fd.CONFIG)["overrides"])
    env.world_factory = _factory(verdict)
    pos: list[tuple[int, int]] = []
    env.on_tick = lambda w: pos.append(tuple(int(x) for x in w.pos))
    obs, info = env.reset(seed=board)
    pos.insert(0, tuple(int(x) for x in env.world.pos))
    row: dict[str, Any] = {"seed": seed, "board": board, "t_fork": t_fork, "group": group_of(case),
                           "rule_action": int(case["rule_action"]), "B_action": int(case["B_action"]),
                           "oracle_rule_surv": case["rule_surv"] == "True", "oracle_B_surv": case["B_surv"] == "True"}
    forked = False
    done = False
    while not done:
        b = int(agent.act(obs, info))
        action = b
        if not forked and int(info["t"]) > t_fork:
            raise RuntimeError(f"시드 {seed} 판 {board}: 갈림 틱 {t_fork}에 판단이 없습니다")
        if not forked and int(info["t"]) == t_fork:
            cand = obs["cand"]
            feats = {"path_sum": np.array([fd._path_sum(float(x)) for x in cand[:, fd.COLS["path_sum"]]]),
                     "progress": cand[:, fd.COLS["progress"]].astype(np.float64)}
            r = fd.rule_choice(feats, np.asarray(info["action_mask"], dtype=bool))
            row["check_B_action"] = b == int(case["B_action"])
            row["check_rule_action"] = r == int(case["rule_action"])
            row["check_rule_cell"] = tuple(int(x) for x in info["candidates"][r]) == cell
            row["hp_fork"] = float(info["view"].hp)
            row["rule_path_sum"] = float(feats["path_sum"][r])
            row["B_path_sum"] = float(feats["path_sum"][b])
            action = r
            forked = True
        obs, _, done, _, info = env.step(action)
    w = env.world
    row.update({"outcome": w.outcome.name, "ticks": int(w.t), "hp_end": float(w.hp), "forked": forked,
                "ticks_after_fork": int(w.t) - t_fork})
    # 보조: 바꾸지 않은 B와 실제 이동이 갈라졌나
    base = _positions(seed, board, verdict)
    n = min(len(base), len(pos))
    split = next((i for i in range(n) if base[i] != pos[i]), None)
    if split is None and len(base) != len(pos):
        split = n
    row["moved_differently"] = split is not None
    row["move_split_after_fork"] = "" if split is None else split - t_fork
    row["seconds"] = round(time.perf_counter() - started, 1)
    return row


def cmd_run(workers: int) -> None:
    cases = last_splits()
    cfg = load_rl_config(fd.CONFIG)
    verdicts = {seed: v for s, seed, v in boards(cfg, role="validation") if s == fd.SCENARIO}
    cells = {(r["seed"], r["board"], r["t"], r["action"]): (int(r["row"]), int(r["col"])) for r in read_rows(SRC / "candidates.csv")}
    tasks = [(c, verdicts[int(c["board"])], cells[(c["seed"], c["board"], c["t"], c["rule_action"])]) for c in cases]
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(run_case, tasks, chunksize=1))
    write_rows(OUT / "cases.csv", rows)
    bad = [(r["seed"], r["board"]) for r in rows
           if not (r["forked"] and r["check_B_action"] and r["check_rule_action"] and r["check_rule_cell"])]
    print(f"{len(rows)}건, {(time.perf_counter() - started) / 60:.1f}분. 기록과 다른 건: {bad}")
    if bad:
        raise SystemExit("갈라지기 전 기록과 다릅니다. 멈추고 확인합니다")
    cmd_summary()


def _count(rows: list[dict[str, str]]) -> str:
    c = Counter(r["outcome"] for r in rows)
    return " / ".join(f"{ENDS[k]} {c.get(k, 0)}" for k in ENDS)


def cmd_summary() -> None:
    rows = read_rows(OUT / "cases.csv")
    lines = [f"사망 판의 마지막 갈림 {len(rows)}건 (지도 {len({r['board'] for r in rows})}개), 길 위험 합 최소 규칙으로 한 번 고른 뒤 B가 끝까지. 탐색용이다.",
             f"\n## 주 결과: 62건 → {_count(rows)}"]
    for s in sorted({r["seed"] for r in rows}):
        sub = [r for r in rows if r["seed"] == s]
        lines.append(f"- 시드 {s} ({len(sub)}건): {_count(sub)}")
    verdict: dict[str, Any] = {"62건": dict(Counter(ENDS[r["outcome"]] for r in rows))}
    for key in ("missed", "both", "rule_dead", "same"):
        sub = [r for r in rows if r["group"] == key]
        won = [r for r in sub if r["outcome"] == "SUCCESS"]
        lines.append(f"\n## {GROUPS[key]} ({len(sub)}건): {_count(sub)}")
        lines.append(f"- 성공한 지도 {len({r['board'] for r in won})}개 (이 묶음의 지도 {len({r['board'] for r in sub})}개)")
        moved = [r for r in sub if r.get("moved_differently") == "True"]
        lines.append(f"- 보조: 바꾼 뒤 실제 이동이 원래 B와 갈라진 건 {len(moved)}/{len(sub)} → {_count(moved)}")
        for s in sorted({r["seed"] for r in sub}):
            part = [r for r in sub if r["seed"] == s]
            lines.append(f"- 시드 {s} ({len(part)}건): {_count(part)}")
        if won:
            lines.append(f"- 성공한 판: 갈림 뒤 도착까지 {np.median([int(r['ticks_after_fork']) for r in won]):.0f}틱(중앙값), "
                         f"남은 체력 중앙값 {np.median([float(r['hp_end']) for r in won]):.1f}")
        verdict[GROUPS[key]] = {"건수": len(sub), **dict(Counter(ENDS[r["outcome"]] for r in sub)),
                                "성공한 지도": len({r["board"] for r in won}),
                                "시드별 성공": {s: sum(r["outcome"] == "SUCCESS" for r in sub if r["seed"] == s)
                                           for s in sorted({r["seed"] for r in sub})}}
    upper = [r for r in rows if r["group"] in ("missed", "both")]
    lines.append(f"\n## 규칙이 B와 다르고 신 판정으로 살 길을 남긴 {len(upper)}건 (상한): {_count(upper)}")
    contra = [r for r in rows if r["outcome"] == "SUCCESS" and r["oracle_rule_surv"] != "True"]
    if contra:
        lines.append(f"- **모순: 신 판정으로 살 길이 없는데 성공한 건 {[(r['seed'], r['board']) for r in contra]}**")
    same_ok = all(r["outcome"] == "DEAD_HAZARD" for r in rows if r["group"] == "same")
    lines.append(f"- 확인: 규칙이 B와 같은 건은 모두 원래대로 사망 → {'예' if same_ok else '아니오'}")
    out = "\n".join(lines)
    print(out)
    (OUT / "summary.txt").write_text(out + "\n", encoding="utf-8")
    (OUT / "verdict.json").write_text(json.dumps(verdict, ensure_ascii=False, indent=1), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=("run", "summary"))
    parser.add_argument("--workers", type=int, default=15)
    args = parser.parse_args()
    if args.cmd == "run":
        cmd_run(args.workers)
    else:
        cmd_summary()


if __name__ == "__main__":
    main()
