"""개발 시드에서 방법별 성공률 (막다른 상태 판정 없음). 이어서 돌릴 수 있게 (시나리오, 방법)마다 파일 하나.
사용: dev_run.py 결과폴더 첫시드 개수 시나리오,시나리오 방법,방법,..."""
import csv, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agents_v import build
from ariadne_nav.config import load_config
from ariadne_nav.eval.runner import play
from ariadne_nav.eval.seeds import check_dev_seeds

out, first, count = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
scens, methods = sys.argv[4].split(","), sys.argv[5].split(",")
seeds = range(first, first + count)
os.makedirs(out, exist_ok=True)
for scen in scens:
    cfg = load_config(scen)
    check_dev_seeds(seeds, cfg)
    for m in methods:
        path = f"{out}/{scen}__{m}__{first}_{count}.csv"
        if os.path.exists(path):
            continue
        t0, rows = time.time(), []
        for s in seeds:
            e, *_ = play(scen, m, s, agent=build(m, cfg, s))
            rows.append([m, s, e.outcome.name, e.ticks, round(e.hp, 3), e.decisions, round(e.decide_ms, 2), e.killer])
        with open(path + ".tmp", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["method", "seed", "outcome", "ticks", "hp", "decisions", "decide_ms", "killer"]); w.writerows(rows)
        os.replace(path + ".tmp", path)
        print(scen, m, sum(r[2] == "SUCCESS" for r in rows), "/", len(rows), f"{time.time()-t0:.0f}s", flush=True)
