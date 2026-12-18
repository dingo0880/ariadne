"""E(최근 이동 기록) 결정적 정책이 새 특징 2개를 어느 쪽으로 쓰나 (11/24 탐색용 진단, 검증 판만, 재학습 없음).

검증 판 300판을 E `final.zip` 결정적으로 다시 돌리며, 판단마다 원래 관측의 확률과 새 특징 두 열(cand 12·13)을
0으로 지운 관측의 확률을 비교한다. 지운 관측은 고르는 데 쓰지 않는다 (판은 원래 평가와 같이 흘러간다).
- 맴돌기 규칙(11/21과 같음)에 걸린 판단과 아닌 판단에서 고른 후보의 특징 값, 지우면 고를 후보의 값
- 특징 값 구간별로 "원래 − 지움" 로그확률(허용 후보끼리 정규화)의 평균. 양수면 그 값이 확률을 올린다.

  python scripts/recent_feature_effect.py     # eval.step5_recent eval 뒤에. 결과 outputs/step5_recent/feature_effect.txt
"""

import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ariadne_nav.eval.step5_diag import _factory, boards  # noqa: E402
from ariadne_nav.rl.settings import load_rl_config  # noqa: E402

MODEL = ROOT / "outputs" / "rl" / "split_E_recent_seed0" / "final.zip"
EVAL = ROOT / "outputs" / "step5_recent" / "val_episodes.csv"
OUT = ROOT / "outputs" / "step5_recent" / "feature_effect.txt"
NEW = slice(12, 14)  # 경로 위험 뒤의 최근 이동 기록 2개
_M = None


def _init() -> None:
    global _M
    import torch
    from sb3_contrib import MaskablePPO

    torch.set_num_threads(1)
    _M = MaskablePPO.load(str(MODEL), device="cpu", n_steps=1, n_envs=1)


def _logits(obs, mask) -> np.ndarray:
    import torch

    t, _ = _M.policy.obs_to_tensor(obs)
    with torch.no_grad():
        d = _M.policy.get_distribution(t, action_masks=np.asarray(mask)[None, :])
    return d.distribution.logits[0].numpy().astype(np.float64)


def _one(task):
    scen, seed, verdict, overrides = task
    from ariadne_nav.env.ariadne_env import AriadneEnv

    env = AriadneEnv(scen, overrides)
    env.world_factory = _factory(verdict)
    obs, info = env.reset(seed=seed)
    hist, rows, done = [], [], False
    while not done:
        pos = (int(info["view"].pos[0]), int(info["view"].pos[1]))
        left = float(info["to_goal"][pos])
        loop = any(max(abs(hist[-lag][0][0] - pos[0]), abs(hist[-lag][0][1] - pos[1])) <= 1 and left >= hist[-lag][1]
                   for lag in range(2, 7) if len(hist) >= lag)
        hist.append((pos, left))
        m = np.asarray(info["action_mask"], dtype=bool)
        lo = _logits(obs, m)
        z = dict(obs, cand=obs["cand"].copy())
        z["cand"][:, NEW] = 0.0
        lz = _logits(z, m)
        a = int(np.argmax(np.where(m, lo, -np.inf)))
        az = int(np.argmax(np.where(m, lz, -np.inf)))
        allowed = np.flatnonzero(m)
        lpo = lo[allowed] - np.logaddexp.reduce(lo[allowed])
        lpz = lz[allowed] - np.logaddexp.reduce(lz[allowed])
        rows.append({
            "loop": loop, "a": a, "az": az,
            "c12": float(obs["cand"][a, 12]), "c13": float(obs["cand"][a, 13]),
            "z12": float(obs["cand"][az, 12]), "z13": float(obs["cand"][az, 13]),
            "cand12": obs["cand"][allowed, 12].tolist(), "cand13": obs["cand"][allowed, 13].tolist(),
            "delta": (lpo - lpz).tolist(), "pa": float(np.exp(lpo[list(allowed).index(a)])),
        })
        obs, _, done, _, info = env.step(a)
    return scen, seed, env.world.outcome.name, env.world.t, rows


def main() -> None:
    cfg = load_rl_config("ppo_split_recent")
    tasks = [(s, seed, v, cfg["overrides"]) for s, seed, v in boards(cfg, None, role="validation")]
    with ProcessPoolExecutor(15, initializer=_init) as ex:
        out = list(ex.map(_one, tasks, chunksize=1))
    with EVAL.open(encoding="utf-8") as f:
        old = {(r["scenario"], int(r["seed"])): (r["outcome"], int(r["ticks"])) for r in csv.DictReader(f)
               if r["method"] == "ppo@E_final_det"}
    lines = [f"평가와 다른 판: {sum(old[(s, sd)] != (o, t) for s, sd, o, t, _ in out)} / {len(out)}"]
    for scen in ("retreat", "radiation", "cqb", None):
        sel = [x for x in out if scen is None or x[0] == scen]
        rows = [r for x in sel for r in x[4]]
        timeout = [r for x in sel if x[2] == "TIMEOUT" for r in x[4]]
        lines.append(f"\n== {scen or '전체'}: 판 {len(sel)}, 판단 {len(rows)}, 시간 초과 판 {sum(x[2] == 'TIMEOUT' for x in sel)}")
        for name, part in (("맴돎", [r for r in rows if r["loop"]]), ("아님", [r for r in rows if not r["loop"]]),
                           ("시간초과 판의 판단", timeout)):
            if not part:
                continue
            lines.append(
                f"  {name:10s} n={len(part):5d}  고른 후보 되밟음 {np.mean([r['c12'] for r in part]):.2f} "
                f"(지우면 고를 후보 {np.mean([r['z12'] for r in part]):.2f}), "
                f"비슷한 선택 {np.mean([r['c13'] for r in part]):.2f} (지우면 {np.mean([r['z13'] for r in part]):.2f}), "
                f"허용 후보 평균 되밟음 {np.mean([np.mean(r['cand12']) for r in part]):.2f}, "
                f"지우면 고르는 후보가 바뀜 {np.mean([r['a'] != r['az'] for r in part]):.1%}, "
                f"고른 확률 {np.mean([r['pa'] for r in part]):.2f}")
        delta = np.concatenate([r["delta"] for r in rows])
        for label, key in (("되밟음", "cand12"), ("비슷한 선택", "cand13")):
            value = np.concatenate([r[key] for r in rows])
            parts = []
            for lo, hi in ((0.0, 0.0), (0.0, 0.3), (0.3, 0.7), (0.7, 1.01)):
                k = value == 0.0 if hi == 0.0 else (value > lo) & (value < hi) if lo == 0.0 else (value >= lo) & (value < hi)
                if k.any():
                    parts.append(f"{'0' if hi == 0.0 else f'[{lo:.1f},{min(hi, 1.0):.1f}]'} n={k.sum()} Δlogp={delta[k].mean():+.3f}")
            lines.append(f"  {label} 값 구간별 로그확률 변화(원래 − 지움): " + " | ".join(parts))
    text = "\n".join(lines)
    OUT.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
