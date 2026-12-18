"""11/24 최종 평가: 새 시드 940000~940199. (시나리오, 방법, 시드 절반)마다 CSV 하나라 이어서 돌릴 수 있다.
사용: eval_940.py 결과폴더 시나리오,시나리오 방법,방법"""
import csv, os, sys, time
from ariadne_nav.eval.runner import evaluate

HALVES = (range(940000, 940100), range(940100, 940200))
out, scens, methods = sys.argv[1], sys.argv[2].split(","), sys.argv[3].split(",")
for scen in scens:
    for m in methods:
        for seeds in HALVES:
            path = f"{out}/2026-11-24_{scen}__{m}__{seeds.start}.csv"
            if os.path.exists(path):
                continue
            t0 = time.time()
            eps = evaluate(scen, [m], seeds, workers=1, judge=True)
            with open(path + ".tmp", "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["method", "seed", "outcome", "ticks", "hp", "mine_on_map", "dead_tick", "decide_ms", "decisions", "killer"])
                for e in sorted(eps, key=lambda x: x.seed):
                    w.writerow([e.method, e.seed, e.outcome.name, e.ticks, f"{e.hp:.1f}", e.mine_on_map, e.dead_tick, f"{e.decide_ms:.3f}", e.decisions, e.killer])
            os.replace(path + ".tmp", path)
            print(scen, m, seeds.start, sum(e.outcome.name == "SUCCESS" for e in eps), "/", len(eps), f"{time.time()-t0:.0f}s", flush=True)
