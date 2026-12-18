"""고정한 비교 기준 3개(greedy, chain_d1, escape_v4)가 그대로인지 확인한다.
1) 지문: hashes.txt에 적은 파일들의 sha256이 지금 파일과 같은가
2) 다시 돌리기: 몇 판을 다시 돌려 11/24 최종 평가 CSV와 결과·틱·체력·판단 수가 같은가
사용 (프로젝트 루트에서): python docs/results/2026-11-24_freeze/check_freeze.py [--hash-only]"""
import csv, hashlib, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EVAL = ROOT / "docs/results/2026-11-23_chain2"
FROZEN = ("greedy", "chain_d1", "escape_v4")
REPLAY = {"cqb": range(940000, 940010), "fire": range(940000, 940005), "radiation": range(940000, 940003)}

bad = []
for line in (HERE / "hashes.txt").read_text(encoding="utf-8").splitlines():
    want, rel = line.split(maxsplit=1)
    got = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
    if got != want:
        bad.append(rel)
print("지문:", "모두 같음" if not bad else f"다름 {bad}")

if "--hash-only" not in sys.argv:
    from ariadne_nav.eval.runner import evaluate
    diff = n = 0
    for scen, seeds in REPLAY.items():
        for m in FROZEN:
            saved = {}
            for start in (940000, 940100):
                for r in csv.DictReader(open(EVAL / f"2026-11-24_{scen}__{m}__{start}.csv", encoding="utf-8")):
                    saved[int(r["seed"])] = r
            for e in evaluate(scen, [m], seeds, workers=1, judge=False):
                r = saved[e.seed]
                now = (e.outcome.name, str(e.ticks), f"{e.hp:.1f}", str(e.decisions))
                old = (r["outcome"], r["ticks"], r["hp"], r["decisions"])
                n += 1
                if now != old:
                    diff += 1
                    print("다름:", scen, m, e.seed, old, "->", now)
    print(f"다시 돌리기: {n}판 중 {n - diff}판 같음")
    bad = bad or diff
sys.exit(1 if bad else 0)
