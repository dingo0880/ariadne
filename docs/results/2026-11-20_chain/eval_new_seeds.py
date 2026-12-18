"""분석 B: 새 시드에서 Greedy, chain_d0, chain_d1 평가 (11/20 사전 기록 참고). 시나리오마다 CSV 하나."""
import csv, sys, time
from pathlib import Path
from ariadne_nav.eval.runner import evaluate

SEEDS = range(930000, 930200)
METHODS = ["greedy", "chain_d0", "chain_d1"]
out = Path(sys.argv[1])
for scen in sys.argv[2:]:
    t0 = time.time()
    eps = evaluate(scen, METHODS, SEEDS, workers=1, judge=True)
    with (out / f"2026-11-20_chain_{scen}_results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "seed", "outcome", "ticks", "hp", "mine_on_map", "dead_tick", "decide_ms", "decisions", "killer"])
        for e in sorted(eps, key=lambda x: (METHODS.index(x.method), x.seed)):
            w.writerow([e.method, e.seed, e.outcome.name, e.ticks, f"{e.hp:.1f}", e.mine_on_map, e.dead_tick, f"{e.decide_ms:.3f}", e.decisions, e.killer])
    print(scen, "done", f"{time.time()-t0:.0f}s", flush=True)
