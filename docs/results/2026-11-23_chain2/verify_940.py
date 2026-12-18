"""analyze_940.py와 다른 길(pandas, scipy.stats.binomtest)로 같은 숫자를 다시 계산한다.
판 수·시드 범위·중복도 함께 확인한다.
사용: verify_940.py 결과폴더 11/20결과폴더"""
import glob, sys
import pandas as pd
from scipy.stats import binomtest

folder, old = sys.argv[1], sys.argv[2]
METHODS = ["greedy", "escape_v2_k1", "escape_v4", "chain_d0", "chain_d1"]
SCENS = ["cbrn", "retreat", "radiation", "urban", "cqb", "fire"]

parts = []
for f in sorted(glob.glob(f"{folder}/2026-11-24_*__*__*.csv")):
    d = pd.read_csv(f, dtype={"dead_tick": str})
    d["scen"] = f.split("2026-11-24_")[1].split("__")[0]
    parts.append(d)
df = pd.concat(parts, ignore_index=True)

# 1) 판 수와 시드 확인
problems = []
for s in SCENS:
    for m in METHODS:
        seeds = df[(df.scen == s) & (df.method == m)].seed
        if len(seeds) != 200 or seeds.nunique() != 200 or set(seeds) != set(range(940000, 940200)):
            problems.append((s, m, len(seeds), seeds.nunique()))
print("판 수 문제:", problems or "없음 (30조합 모두 시드 940000~940199 각 1번)")

df["ok"] = df.outcome == "SUCCESS"
wide = df.pivot_table(index=["scen", "seed"], columns="method", values="ok", aggfunc="first")
print("짝지은 판 수:", len(wide), "/ 빈칸:", int(wide.isna().sum().sum()))

# 2) 성공 수
print("\n성공 수 (시나리오별, 합)")
print(wide.groupby("scen")[METHODS].sum().astype(int).reindex(SCENS).to_string())
print("합", wide[METHODS].sum().astype(int).to_dict())

# 3) 결과 종류
print("\n결과 종류 (합산)")
print(df.pivot_table(index="outcome", columns="method", values="seed", aggfunc="count", fill_value=0)[METHODS].to_string())
df["dead"] = df.dead_tick.fillna("").str.strip().isin(["", "None"]) == False
print("\n막다른 상태에 빠진 판 수:", df.groupby("method").dead.sum()[METHODS].astype(int).to_dict())


def mc(a, b, sub):
    w = int((sub[a] & ~sub[b]).sum())
    l = int((sub[b] & ~sub[a]).sum())
    p = binomtest(w, w + l, 0.5).pvalue if w + l else 1.0
    return w, l, p


print("\n짝 비교 (정확 McNemar = 엇갈린 판의 이항검정)")
for a, b in [("escape_v4", "escape_v2_k1"), ("chain_d1", "chain_d0"), ("escape_v4", "greedy"),
             ("chain_d1", "greedy"), ("chain_d0", "greedy"), ("escape_v4", "chain_d1")]:
    w, l, p = mc(a, b, wide)
    print(f"{a} vs {b} 합산: {w} : {l}, p = {p:.4g}")
    for s in SCENS:
        w, l, p = mc(a, b, wide.loc[s])
        print(f"   {s}: {w} : {l}, p = {p:.3g}")

# 4) 11/20 시드 930000번대와 합친 d1 vs d0
olds = []
for f in glob.glob(f"{old}/2026-11-20_chain_*_results.csv"):
    d = pd.read_csv(f)
    d["scen"] = f.split("2026-11-20_chain_")[1].split("_results")[0]
    olds.append(d)
o = pd.concat(olds, ignore_index=True)
o["ok"] = o.outcome == "SUCCESS"
ow = o.pivot_table(index=["scen", "seed"], columns="method", values="ok", aggfunc="first")
w0, l0, _ = mc("chain_d1", "chain_d0", ow)
w1, l1, _ = mc("chain_d1", "chain_d0", wide)
print(f"\n930000번대: {len(ow)}판, d1만 {w0} : d0만 {l0}")
print(f"합친 {len(ow) + len(wide)}판: {w0 + w1} : {l0 + l1}, p = {binomtest(w0 + w1, w0 + w1 + l0 + l1, 0.5).pvalue:.4g}")
