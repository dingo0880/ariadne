"""분석 A·B 집계. 결과를 보기 전에 고정한 계산 (11/20 사전 기록 참고)."""
import csv, glob, sys
from collections import defaultdict
from math import comb
import numpy as np

def mcnemar_p(w, l):
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)

def part_b(folder):
    print("## 분석 B: 새 시드 930000~930199\n")
    allrows = defaultdict(dict)
    print("| 시나리오 | 방법 | 성공 | 시간 초과 | 막다른 상태 |\n|---|---|---|---|---|")
    for f in sorted(glob.glob(f"{folder}/2026-11-20_chain_*_results.csv")):
        scen = f.split("_chain_")[1].replace("_results.csv", "")
        rows = list(csv.DictReader(open(f)))
        for m in ("greedy", "chain_d0", "chain_d1"):
            mr = [r for r in rows if r["method"] == m]
            n = len(mr)
            succ = sum(r["outcome"] == "SUCCESS" for r in mr)
            tout = sum(r["outcome"] == "TIMEOUT" for r in mr)
            dead = sum(r["dead_tick"] not in ("", "None") for r in mr)
            print(f"| {scen} | {m} | {succ}/{n} ({100*succ/n:.1f}%) | {100*tout/n:.1f}% | {100*dead/n:.1f}% |")
            for r in mr:
                allrows[(scen, int(r["seed"]))][m] = r["outcome"] == "SUCCESS"
    print("\n| 비교 | 범위 | 앞쪽만 성공 | 뒤쪽만 성공 | 차이 | p (정확 McNemar) |\n|---|---|---|---|---|---|")
    scens = sorted({s for s, _ in allrows})
    for a, b in (("chain_d1", "chain_d0"), ("chain_d1", "greedy"), ("chain_d0", "greedy")):
        for scope in ["합산"] + scens:
            keys = [k for k in allrows if scope == "합산" or k[0] == scope]
            w = sum(allrows[k][a] and not allrows[k][b] for k in keys)
            l = sum(allrows[k][b] and not allrows[k][a] for k in keys)
            print(f"| {a} vs {b} | {scope} | {w} | {l} | {100*(w-l)/len(keys):+.1f}%p | {mcnemar_p(w, l):.3g} |")

def within_auc(groups, col, higher_better):
    wins = pairs = 0.0
    for rows in groups:
        pos = [r[col] for r in rows if r["label"] == 1]
        neg = [r[col] for r in rows if r["label"] == 0]
        if not pos or not neg:
            continue
        p = np.array(pos)[:, None]; q = np.array(neg)[None, :]
        if not higher_better:
            p, q = -p, -q
        wins += float((p > q).sum() + 0.5 * (p == q).sum())
        pairs += p.size * q.size
    return wins / pairs if pairs else float("nan"), pairs

def part_a(files):
    print("\n## 분석 A: 개발 판 결정 안 AUC (행동: Greedy)\n")
    cols = [("count_k1", True), ("count_k2", True), ("cell_risk", False), ("d0", False), ("d1", False)]
    data = defaultdict(lambda: defaultdict(list))  # scen -> (seed, decision) -> rows
    for f in files:
        for r in csv.DictReader(open(f)):
            row = {c: float(r[c]) for c, _ in cols}
            row["label"] = int(r["label"])
            data[r["scenario"]][(int(r["seed"]), int(r["decision"]))].append(row)
    rng = np.random.default_rng(20261120)
    print("| 범위 | 판단(섞인 것) | " + " | ".join(c for c, _ in cols) + " | d1−count_k1 (95% 구간) | d1−d0 (95% 구간) |")
    print("|---|---|" + "---|" * (len(cols) + 2))
    for scope in ["합산"] + sorted(data):
        groups = {}
        for s in data:
            if scope in ("합산", s):
                for key, rows in data[s].items():
                    groups[(s,) + key] = rows
        mixed = sum(1 for g in groups.values() if len({r["label"] for r in g}) == 2)
        aucs = {c: within_auc(groups.values(), c, h)[0] for c, h in cols}
        boards = sorted({k[:2] for k in groups})
        by_board = defaultdict(list)
        for k, g in groups.items():
            by_board[k[:2]].append(g)
        diffs = {"k1": [], "d0": []}
        for _ in range(1000):
            pick = [boards[i] for i in rng.integers(0, len(boards), len(boards))]
            gs = [g for b in pick for g in by_board[b]]
            a1 = within_auc(gs, "d1", False)[0]
            diffs["k1"].append(a1 - within_auc(gs, "count_k1", True)[0])
            diffs["d0"].append(a1 - within_auc(gs, "d0", False)[0])
        ci = {k: np.nanpercentile(v, [2.5, 97.5]) for k, v in diffs.items()}
        print(f"| {scope} | {mixed} | " + " | ".join(f"{aucs[c]:.3f}" for c, _ in cols)
              + f" | {aucs['d1']-aucs['count_k1']:+.3f} ({ci['k1'][0]:+.3f}~{ci['k1'][1]:+.3f}) | {aucs['d1']-aucs['d0']:+.3f} ({ci['d0'][0]:+.3f}~{ci['d0'][1]:+.3f}) |")

if __name__ == "__main__":
    folder = sys.argv[1]
    if glob.glob(f"{folder}/2026-11-20_chain_*_results.csv"):
        part_b(folder)
    files = sorted(glob.glob(f"{folder}/2026-11-20_auc_*.csv"))
    if files:
        part_a(files)
