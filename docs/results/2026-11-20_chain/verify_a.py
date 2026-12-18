"""분석 A 독립 재계산 (pandas, 판단별 승·짝 수를 미리 구해 부트스트랩). analyze.py와 같은 난수 순서."""
import glob, sys
import numpy as np, pandas as pd

folder = sys.argv[1]
d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{folder}/2026-11-20_auc_*.csv"))])
cols = {"count_k1": 1, "count_k2": 1, "cell_risk": -1, "d0": -1, "d1": -1}
recs = []
for (s, seed, dec), g in d.groupby(["scenario", "seed", "decision"], sort=False):
    lab = g.label.to_numpy()
    if lab.min() == lab.max():
        recs.append((s, seed, dec, 0) + (0.0,) * 5)
        continue
    row = []
    for c, sign in cols.items():
        v = sign * g[c].to_numpy(float)
        p, q = v[lab == 1][:, None], v[lab == 0][None, :]
        row.append(float((p > q).sum() + 0.5 * (p == q).sum()))
    recs.append((s, seed, dec, int((lab == 1).sum() * (lab == 0).sum())) + tuple(row))
t = pd.DataFrame(recs, columns=["scenario", "seed", "decision", "pairs"] + list(cols))
print("rows", len(d), "decisions", len(t), "mixed", int((t.pairs > 0).sum()))
rng = np.random.default_rng(20261120)
for scope in ["합산"] + sorted(t.scenario.unique()):
    u = t if scope == "합산" else t[t.scenario == scope]
    b = u.groupby(["scenario", "seed"], sort=True)[["pairs"] + list(cols)].sum()
    auc = {c: b[c].sum() / b.pairs.sum() for c in cols}
    arr = b.to_numpy()
    k1, d0 = [], []
    for _ in range(1000):
        s = arr[rng.integers(0, len(arr), len(arr))].sum(0)
        a1 = s[5] / s[0]
        k1.append(a1 - s[1] / s[0]); d0.append(a1 - s[4] / s[0])
    ci1, ci0 = np.nanpercentile(k1, [2.5, 97.5]), np.nanpercentile(d0, [2.5, 97.5])
    print(scope, int((u.pairs > 0).sum()), " ".join(f"{c}={auc[c]:.3f}" for c in cols),
          f"d1-k1={auc['d1']-auc['count_k1']:+.3f} ({ci1[0]:+.3f}~{ci1[1]:+.3f})",
          f"d1-d0={auc['d1']-auc['d0']:+.3f} ({ci0[0]:+.3f}~{ci0[1]:+.3f})")
