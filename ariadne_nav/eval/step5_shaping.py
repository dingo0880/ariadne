"""Step 5 성능 개선 2번: 진행 보상 S (11/29). 학습은 `rl/train.py --config ppo_split_shaping --init-from ...`로 한다.

S = B(추출기 분리형, 시간 초과 0) + 목표형 판의 진행 보상 (CLAUDE.md 9장). 판정 규칙은 PROGRESS.md 11/29에 먼저 적었다.

- 평가: 시드 0·1·2의 S `final.zip`을 혼합 검증 판(2000000~2000099, 300판)에서 결정적으로.
- B: 같은 시드의 40만 B 기록(11/25, `ppo@B_s{s}_det`)과 판마다 짝짓는다. 판정은 채택 기준(H와 같은 규칙)이다.
- 비교 전용 판, 합격 판정용 판, 시험 판은 쓰지 않는다.

실행 (PC):
  python -m ariadne_nav.eval.step5_shaping eval
  python -m ariadne_nav.eval.step5_shaping summary
결과: outputs/step5_shaping/
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from ariadne_nav.eval.step5_diag import NAMES, boards, read_rows, run_pool, write_rows
from ariadne_nav.eval.step5_hp_change import map_bootstrap
from ariadne_nav.eval.step5_long import HEAD, SCENARIOS, SEEDS, VAL_B40, VAL_GREEDY, _by, _line, _sum, judge, kind, pair
from ariadne_nav.eval.step5_recent import _episode
from ariadne_nav.rl.settings import load_rl_config

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "step5_shaping"
RUNS = ROOT / "outputs" / "rl"
CONFIG = "ppo_path_risk"  # 관측 설정은 B와 같다 (보상은 평가 결과에 영향이 없다)


def model_path(seed: int) -> Path:
    return RUNS / f"split_S_shaping_seed{seed}" / "final.zip"


def method_name(seed: int) -> str:
    return f"ppo@S_s{seed}_det"


def cmd_eval(workers: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "val_episodes.csv"
    done = Counter(r["method"] for r in read_rows(path))
    cfg = load_rl_config(CONFIG)
    base = boards(cfg, role="validation")
    for s in SEEDS:
        model, method = model_path(s), method_name(s)
        info = model.parent / "run.json"
        if not model.exists() or json.loads(info.read_text(encoding="utf-8")).get("status") != "complete":
            raise SystemExit(f"{method}: 학습이 끝나지 않았습니다 ({model.parent})")
        if done.get(method, 0) == len(base):
            continue
        if done.get(method, 0):
            raise ValueError(f"{method}: 일부만 기록돼 있습니다. 그 줄을 지우고 다시 돌리세요")
        started = time.perf_counter()
        rows = run_pool([(method, sc, seed, v, cfg["overrides"]) for sc, seed, v in base], _episode, model, workers)
        for r in rows:
            r.update(model=str(model), seed_run=s, boards="validation")
        write_rows(path, rows, append=True)
        c = Counter(kind(r["outcome"]) for r in rows)
        print(f"{method}: 성공 {c['성공']} 사망 {c['사망']} 시간 초과 {c['시간 초과']} ({time.perf_counter() - started:.0f}초)", flush=True)
    cmd_summary()


def _boot(new_by: dict[int, dict], old_by: dict[int, dict]) -> list[float]:
    keys = sorted(new_by[SEEDS[0]])
    diffs = {k: float(np.mean([float(new_by[s][k]["outcome"] == "SUCCESS") - float(old_by[s][k]["outcome"] == "SUCCESS")
                               for s in SEEDS])) for k in keys}
    return list(map_bootstrap(diffs))


def cmd_summary() -> None:
    rows = read_rows(OUT / "val_episodes.csv")
    b40 = read_rows(VAL_B40)
    greedy = _by(read_rows(VAL_GREEDY), "greedy")
    new_by = {s: _by(rows, method_name(s)) for s in SEEDS}
    old_by = {s: _by(b40, f"ppo@B_s{s}_det") for s in SEEDS}
    if any(len(new_by[s]) != len(greedy) for s in SEEDS):
        raise SystemExit("세 시드가 다 평가되지 않았습니다")
    lines = ["# Step 5 성능 개선 2번: 진행 보상 S (11/29, 40만 판단, 혼합 검증 판 300판, 결정적)", "",
             "## 주 판정: S 대 40만 B", HEAD]
    per_seed = {s: pair(new_by[s], old_by[s]) for s in SEEDS}
    for s in SEEDS:
        lines.append(_line(f"시드 {s}: B → S", per_seed[s]))
    total = _sum(list(per_seed.values()))
    d, lo, hi = _boot(new_by, old_by)
    lines.append(_line("세 시드 합", total) + f" 지도별 재표집 {d:+.1%} [{lo:+.1%}, {hi:+.1%}]")
    verdict: dict[str, Any] = judge(per_seed, total)
    verdict.update({"시드별": per_seed, "세 시드 합": {**total, "지도별 재표집": [d, lo, hi]}})
    lines.append(f"\n**판정 (PROGRESS.md 11/29 규칙): {verdict['판정']}** (시드별 만족 {verdict['시드별 만족']})")
    lines.append("맴돌기 판단 비율 B → S: " + "; ".join(
        f"시드 {s} {per_seed[s]['loop_old']:.1%} → {per_seed[s]['loop_new']:.1%}" for s in SEEDS))
    lines += ["", "시나리오별 (세 시드 합, 판정에 안 씀):", HEAD]
    for sc in SCENARIOS:
        sts = [pair({k: v for k, v in new_by[s].items() if k[0] == sc}, {k: v for k, v in old_by[s].items() if k[0] == sc}) for s in SEEDS]
        lines.append(_line(NAMES[sc], _sum(sts)))
    lines += ["", "Greedy와 (판정에 안 씀):", HEAD]
    g_by = {s: greedy for s in SEEDS}
    vs_g = {s: pair(new_by[s], greedy) for s in SEEDS}
    for s in SEEDS:
        lines.append(_line(f"시드 {s}: Greedy → S", vs_g[s]))
    d, lo, hi = _boot(new_by, g_by)
    lines.append(_line("세 시드 합: Greedy → S", _sum(list(vs_g.values()))) + f" 지도별 재표집 {d:+.1%} [{lo:+.1%}, {hi:+.1%}]")
    verdict["Greedy 대비 합"] = {**_sum(list(vs_g.values())), "지도별 재표집": [d, lo, hi]}
    text = "\n".join(lines)
    print(text)
    (OUT / "summary.md").write_text(text + "\n", encoding="utf-8")
    (OUT / "verdict.json").write_text(json.dumps(verdict, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=("eval", "summary"))
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    if args.cmd == "eval":
        cmd_eval(args.workers)
    else:
        cmd_summary()


if __name__ == "__main__":
    main()
