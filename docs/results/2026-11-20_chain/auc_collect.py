"""개발 판에서 후보별 점수와 오라클 생존 판정을 모은다 (분석 A, 11/20 사전 기록 참고).

행동은 Greedy가 한다. 판단마다 고를 수 있는 후보 전부에 대해:
  count_k1, count_k2 (EscapeCount가 세는 다음 후보 수), cell_risk (후보 칸 하나의 위험),
  d0 (후보까지 손실), d1 (후보까지 + 목표까지 손실),
  label = 그 후보까지 계획된 길을 실제 위협 속에서 끝까지 걸었을 때 살아 있고, 그 상태에서 오라클이 살 길을 찾는가.
"""
import csv, sys, time
import numpy as np
from ariadne_nav.agents.chain_survival import ChainSurvival
from ariadne_nav.agents.escape_count import EscapeCount
from ariadne_nav.agents.greedy import Greedy
from ariadne_nav.agents.oracle import Oracle, State
from ariadne_nav.core.pathing import plan_path
from ariadne_nav.env.ariadne_env import AriadneEnv
from ariadne_nav.eval.seeds import check_dev_seeds

scen, first, count, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
every = int(sys.argv[5]) if len(sys.argv) > 5 else 1
env = AriadneEnv(scen)
check_dev_seeds(range(first, first + count), env.cfg)
greedy, cs = Greedy(env.cfg), ChainSurvival(env.cfg, lookahead=True)
e1, e2 = EscapeCount(env.cfg, 1), EscapeCount(env.cfg, 2)
fields = ["scenario", "seed", "decision", "t", "cand", "count_k1", "count_k2", "cell_risk", "d0", "d1", "late", "label", "oracle_s"]
with open(out, "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=fields); wr.writeheader()
    for seed in range(first, first + count):
        t0 = time.time()
        obs, info = env.reset(seed=seed)
        oracle = Oracle(env.cfg, seed)
        done, k, rows = False, 0, 0
        while not done:
            w = env.world
            if k % every == 0:
                view = info["view"]
                c1, _, allowed = e1.goal_counts(info)
                c2, _, _ = e2.goal_counts(info)
                sc = cs.scores(info)
                risk = view.risk_map()
                state = State(w.t, w.pos, w.hp, w.budget, w.path[0] if w.path else None)
                for i, a in enumerate(allowed.tolist()):
                    cell = tuple(int(x) for x in info["candidates"][a])
                    path = plan_path(w.known_cost, w.pos, cell, risk, w.risk_weight, w.graph)
                    ts = time.time()
                    after = oracle.advance(state, path, oracle.horizon) if path or cell == w.pos else None
                    label = after is not None and (after.pos == oracle.goal or oracle.solvable(after))
                    late = bool(sc["arrive"][i] + sc["left"][i] > view.deadline_ticks)
                    wr.writerow({"scenario": scen, "seed": seed, "decision": k, "t": w.t, "cand": a,
                                 "count_k1": int(c1[i]), "count_k2": int(c2[i]), "cell_risk": float(risk[cell]),
                                 "d0": float(sc["to_cand"][i]), "d1": float(sc["to_cand"][i] + sc["after"][i]),
                                 "late": int(late), "label": int(label), "oracle_s": round(time.time() - ts, 3)})
                    rows += 1
            obs, _, done, _, info = env.step(greedy.act(obs, info))
            k += 1
        f.flush()
        print(scen, seed, "decisions", k, "rows", rows, f"{time.time()-t0:.0f}s", flush=True)
