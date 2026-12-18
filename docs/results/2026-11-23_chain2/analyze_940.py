"""11/24 최종 평가 집계. 결과를 보기 전에 고정 (00_사전기록.md 참고).
사용: analyze_940.py 결과폴더 [11/20 결과폴더]"""
import csv, glob, sys
from collections import defaultdict
from math import comb

METHODS = ("greedy", "escape_v2_k1", "escape_v4", "chain_d0", "chain_d1")
SCENS = ("cbrn", "retreat", "radiation", "urban", "cqb", "fire")


def mcnemar_p(w, l):
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def load(folder):
    rows = defaultdict(dict)  # (scen, seed) -> method -> row
    for f in glob.glob(f"{folder}/2026-11-24_*__*__*.csv"):
        scen = f.split("2026-11-24_")[1].split("__")[0]
        for r in csv.DictReader(open(f, encoding="utf-8")):
            rows[(scen, int(r["seed"]))][r["method"]] = r
    return rows


def pairs(rows, a, b, scope):
    keys = [k for k in rows if scope in ("합산", k[0]) and a in rows[k] and b in rows[k]]
    w = sum(rows[k][a]["outcome"] == "SUCCESS" and rows[k][b]["outcome"] != "SUCCESS" for k in keys)
    l = sum(rows[k][b]["outcome"] == "SUCCESS" and rows[k][a]["outcome"] != "SUCCESS" for k in keys)
    return w, l, len(keys)


def main(folder, old=None):
    rows = load(folder)
    print("## 새 시드 940000~940199\n")
    print("| 시나리오 | 방법 | 판 | 성공 | 시간 초과 | 막다른 상태 |\n|---|---|---|---|---|---|")
    for scen in SCENS + ("합산",):
        for m in METHODS:
            rs = [v[m] for k, v in rows.items() if scen in ("합산", k[0]) and m in v]
            if not rs:
                continue
            n = len(rs)
            s = sum(r["outcome"] == "SUCCESS" for r in rs)
            t = sum(r["outcome"] == "TIMEOUT" for r in rs)
            dead = sum(r["dead_tick"] not in ("", "None") for r in rs)
            print(f"| {scen} | {m} | {n} | {s} ({100*s/n:.1f}%) | {100*t/n:.1f}% | {100*dead/n:.1f}% |")
    print("\n| 비교 | 범위 | 앞쪽만 성공 | 뒤쪽만 성공 | 차이 | p (정확 McNemar) |\n|---|---|---|---|---|---|")
    comps = (("escape_v4", "escape_v2_k1"), ("chain_d1", "chain_d0"), ("escape_v4", "greedy"),
             ("chain_d1", "greedy"), ("chain_d0", "greedy"), ("escape_v4", "chain_d1"))
    for a, b in comps:
        for scope in ("합산",) + SCENS:
            w, l, n = pairs(rows, a, b, scope)
            if n:
                print(f"| {a} vs {b} | {scope} | {w} | {l} | {100*(w-l)/n:+.1f}%p | {mcnemar_p(w, l):.3g} |")
    if old:
        # 보조: 11/20 시드 930000번대와 합친 d1 vs d0 (2400판)
        w0 = l0 = n0 = 0
        for f in glob.glob(f"{old}/2026-11-20_chain_*_results.csv"):
            by = defaultdict(dict)
            for r in csv.DictReader(open(f, encoding="utf-8")):
                by[int(r["seed"])][r["method"]] = r["outcome"] == "SUCCESS"
            for v in by.values():
                w0 += v["chain_d1"] and not v["chain_d0"]
                l0 += v["chain_d0"] and not v["chain_d1"]
                n0 += 1
        w, l, n = pairs(rows, "chain_d1", "chain_d0", "합산")
        print(f"\n보조 — chain_d1 vs chain_d0, 930000번대 + 940000번대 ({n0 + n}판): {w0 + w} : {l0 + l}, p = {mcnemar_p(w0 + w, l0 + l):.3g}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
