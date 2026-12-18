"""B 결정적 시간 초과 판에서 고리의 모양과 막다른 상태가 된 시점을 본다 (11/21 맴돌기 진단 보조, 검증 판만).

판 뒤 절반의 판단마다 왜 다시 골랐는지 나눈다: 중간목표 도착(arrived) / 8틱 경과(timer) / 그 밖(새 위험 발견 등).
고른 후보 칸이 몇 가지인지, 가장 많이 고른 두 칸의 비율도 센다. 그리고 판 전체 기록으로 처음 막다른 상태가 된 틱을 잰다.

  python scripts/loop_kind.py      # scripts/loop_branch.py run 뒤에. 결과 outputs/step5_loop_branch/loop_kind.csv
"""

import csv
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import loop_branch as lb  # noqa: E402
from ariadne_nav.eval.runner import play  # noqa: E402
from ariadne_nav.eval.step5_diag import _factory, boards  # noqa: E402
from ariadne_nav.rl.settings import load_rl_config  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "step5_loop_branch" / "loop_kind.csv"


def one(task):
    import time
    from ariadne_nav.core.solver import Solver
    from ariadne_nav.rl import board_cache
    s, seed, verdict, overrides = task
    if True:
        ag = lb.LoopAgent(lb._MODEL, None)
        log = []
        orig = ag.act

        def act(obs, info, orig=orig, log=log):
            a = orig(obs, info)
            log.append((int(info["t"]), tuple(int(x) for x in info["view"].pos), tuple(int(x) for x in info["candidates"][a]), a))
            return a

        ag.act = act
        ep, env, trace = play(s, "ppo", seed, overrides, on_tick=ag.see, agent=ag, world_factory=_factory(verdict))
        assert ep.outcome.name == "TIMEOUT"
        replan = int(env.cfg["action"]["replan_every"])
        half = ep.ticks // 2
        kinds = Counter()
        for (t0, _, target, _), (t1, pos1, _, _) in zip(log, log[1:]):
            if t1 < half:
                continue
            if pos1 == target:
                kinds["arrived"] += 1
            elif t1 - t0 == replan:
                kinds["timer"] += 1
            else:
                kinds["other"] += 1
        late = [x for x in log if x[0] >= half]
        targets_late = Counter(x[2] for x in late)
        positions_late = Counter(x[1] for x in late)
        top2 = sum(n for _, n in targets_late.most_common(2))
        fresh = board_cache.ReplayWorld(env.cfg, seed, verdict)
        solver = Solver(fresh.board, fresh.zone, fresh.layers, fresh.max_ticks, fresh.mode, fresh.goal, fresh.graph)
        started = time.perf_counter()
        dead = solver.first_dead_tick(trace)
        row = {
            "scenario": s, "seed": seed, "decisions_late": len(late), "arrived": kinds["arrived"], "timer": kinds["timer"],
            "other": kinds["other"], "distinct_targets": len(targets_late), "top2_target_share": round(top2 / max(len(late), 1), 3),
            "distinct_decision_cells": len(positions_late), "half_cells": len({p.pos for p in trace[len(trace) // 2:]}),
            "goal_chosen_late": sum(x[3] == 0 for x in late),
            "ticks": ep.ticks, "dead_tick": dead if dead is not None else "",
            "dead_frac": round(dead / ep.ticks, 3) if dead is not None else "",
            "dead_seconds": round(time.perf_counter() - started, 1),
        }
        return row


def main() -> None:
    from concurrent.futures import ProcessPoolExecutor
    cfg = load_rl_config(lb.CONFIG)
    verdicts = {(s, seed): v for s, seed, v in boards(cfg, role="validation")}
    with (ROOT / "outputs" / "step5_split" / "val_episodes.csv").open(encoding="utf-8") as f:
        targets = [(r["scenario"], int(r["seed"])) for r in csv.DictReader(f)
                   if r["method"] == lb.METHOD and r["outcome"] == "TIMEOUT"]
    tasks = [(s, seed, verdicts[(s, seed)], cfg["overrides"]) for s, seed in targets]
    rows = []
    with ProcessPoolExecutor(max_workers=8, initializer=lb._init, initargs=(str(lb.MODEL),)) as pool:
        for row in pool.map(one, tasks, chunksize=1):
            rows.append(row)
            print(row, flush=True)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
