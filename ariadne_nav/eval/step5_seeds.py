"""Step 5 학습 시드 비교 (11/25). 학습 시드 0·1·2마다 B(추출기 분리형)와 E(B + 최근 이동 기록)를 짝지어 본다.

학습은 `rl/train.py` 문서의 "학습 시드 비교" 명령으로 한다. 시드 s의 B와 E는 같은 학습 전 모델
(`outputs/rl/init_path_risk_seed{s}`, 시드 0은 `ppo_path_risk_seed0`)에서 출발한다. 판정 규칙은 PROGRESS.md 11/25에 먼저 적었다.

쓰는 판: 검증 판(2000000~2000099)만. 비교 전용 판, 합격 판정용 판, 시험 판은 쓰지 않는다.
판마다 기록하는 것은 최근 이동 기록 실험(`eval/step5_recent.py`)과 같다 (끝, 틱, 맴돌기 지표).
시드 0은 다시 돌려 11/24 기록(outputs/step5_recent/val_episodes.csv)과 끝·틱이 같은지 본다.

실행 (PC):
  python -m ariadne_nav.eval.step5_seeds eval       # 시드마다 B·E, 결정적·확률대로
  python -m ariadne_nav.eval.step5_seeds summary    # 시드별 표, 짝 비교, 판정

결과: outputs/step5_seeds/. 학습 저장본은 읽기만 한다.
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

from ariadne_nav.eval.report import wilson
from ariadne_nav.eval.step5_diag import NAMES, boards, read_rows, run_pool, write_rows
from ariadne_nav.eval.step5_recent import _by, _episode, _paired, _rates
from ariadne_nav.rl.settings import load_rl_config

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "step5_seeds"
RUNS = ROOT / "outputs" / "rl"
OLD = ROOT / "outputs" / "step5_recent" / "val_episodes.csv"
SEEDS = (0, 1, 2)
# 관측 설정은 step5_recent와 같다 (B는 경로 위험까지, E는 최근 이동 기록까지)
CONFIGS = {"B": "ppo_path_risk", "E": "ppo_split_recent"}
RUN_NAMES = {"B": "split_B_separate_seed{s}", "E": "split_E_recent_seed{s}"}


def methods() -> list[tuple[str, Path, str, bool]]:
    """(방법 이름, 저장본, 관측 설정, 확률대로 뽑나). 결정적을 먼저 돌린다."""
    out = []
    for sampled in (False, True):
        for s in SEEDS:
            for arm in ("B", "E"):
                name = f"ppo@{arm}_s{s}_{'sample' if sampled else 'det'}"
                out.append((name, RUNS / RUN_NAMES[arm].format(s=s) / "final.zip", CONFIGS[arm], sampled))
    return out


def old_name(method: str) -> str | None:
    """시드 0의 이름을 11/24 기록의 이름으로 바꾼다. 다른 시드는 예전 기록이 없다."""
    return method.replace("_s0_", "_final_") if "_s0_" in method else None


def cmd_eval(workers: int, limit: int | None) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "val_episodes.csv"
    done = Counter(r["method"] for r in read_rows(path))
    old = {(r["method"], r["scenario"], int(r["seed"])): (r["outcome"], int(r["ticks"])) for r in read_rows(OLD)}
    for method, model, config, sampled in methods():
        if not model.exists():
            print(f"{method}: 저장본이 없어 건너뜁니다 ({model})")
            continue
        cfg = load_rl_config(config)
        base = boards(cfg, limit, role="validation")
        if done.get(method, 0) == len(base):
            continue
        if done.get(method, 0):
            raise ValueError(f"{method}: 일부만 기록돼 있습니다. 그 줄을 지우고 다시 돌리세요")
        started = time.perf_counter()
        rows = run_pool([(method, s, seed, v, cfg["overrides"]) for s, seed, v in base], _episode, model, workers, sampled=sampled)
        mismatch = 0
        for row in rows:
            row["model"] = str(model)
            row["config"] = config
            row["boards"] = "validation"
            key = old_name(method)
            before = old.get((key, row["scenario"], row["seed"])) if key else None
            row["reproduced"] = "" if before is None else before == (row["outcome"], row["ticks"])
            mismatch += before is not None and before != (row["outcome"], row["ticks"])
        write_rows(path, rows, append=True)
        rate = np.mean([r["outcome"] == "SUCCESS" for r in rows])
        print(f"{method}: {rate:.1%} ({time.perf_counter() - started:.0f}초)"
              + (f", 예전 기록과 다른 판 {mismatch}" if mismatch else ""), flush=True)
        if mismatch:
            raise SystemExit(f"{method}: 예전 평가와 결과가 다른 판이 {mismatch}개입니다. 멈추고 확인합니다")
    cmd_summary()


CHECKS = (
    ("성공", lambda r: r["outcome"] == "SUCCESS"),
    ("사망 안 함", lambda r: not r["outcome"].startswith("DEAD")),
    ("시간 초과 안 함", lambda r: r["outcome"] != "TIMEOUT"),
)


def cmd_summary() -> None:
    rows = read_rows(OUT / "val_episodes.csv")
    if not rows:
        raise SystemExit("평가 기록이 없습니다. eval을 먼저 돌리세요")
    present = list(dict.fromkeys(r["method"] for r in rows))
    scenarios = list(dict.fromkeys(r["scenario"] for r in rows))
    table = []
    for m in present:
        mine = [r for r in rows if r["method"] == m]
        bad = sum(r["reproduced"] == "False" for r in mine)
        for scope in ("all", *scenarios):
            sub = mine if scope == "all" else [r for r in mine if r["scenario"] == scope]
            t = {"method": m, "scenario": scope, **_rates(sub)}
            lo, hi = wilson(t["success"], t["n"])
            t.update(success_lo=lo, success_hi=hi, not_reproduced=bad if scope == "all" else "")
            table.append(t)
    write_rows(OUT / "val_summary.csv", table)

    lines = ["시드별 결정적 (성공 / 사망 / 시간 초과, 300판):"]
    for mode in ("det", "sample"):
        if mode == "sample":
            lines += ["", "시드별 확률대로 (보조):"]
        for t in table:
            if t["scenario"] != "all" or not t["method"].endswith(mode):
                continue
            n = t["n"]
            lines.append(
                f"  {t['method']:>16s}: 성공 {t['success']:3d} ({t['success'] / n:.1%}) 사망 {t['death']:3d} 시간 초과 {t['timeout']:3d} | "
                f"맴돌기 판단 비율 {t['loop_share']:.1%}, 좁게 맴돈 시간 초과 {t['tight_timeouts']}"
                + (f" | 예전 기록과 다름 {t['not_reproduced']}" if t["not_reproduced"] else ""))
    lines += ["", "시나리오별 결정적 (성공 / 사망 / 시간 초과):"]
    for t in table:
        if t["scenario"] == "all" or not t["method"].endswith("det"):
            continue
        lines.append(f"  {t['method']:>16s} {NAMES.get(t['scenario'], t['scenario']):6s}: "
                     f"{t['success']} / {t['death']} / {t['timeout']}  (맴돌기 판단 비율 {t['loop_share']:.1%})")

    pairs = []
    for s in SEEDS:
        for mode in ("det", "sample"):
            first, second = f"ppo@E_s{s}_{mode}", f"ppo@B_s{s}_{mode}"
            if first not in present or second not in present:
                continue
            a, b = _by(rows, first), _by(rows, second)
            for scope in ("all", *scenarios):
                keys = [k for k in a if scope == "all" or k[0] == scope]
                for label, good in CHECKS:
                    p = _paired({k: a[k] for k in keys}, {k: b[k] for k in keys}, good)
                    lo, hi = p.interval
                    pairs.append({"seed": s, "mode": mode, "first": first, "second": second, "scenario": scope,
                                  "measure": label, "wins": p.wins, "losses": p.losses, "total": p.total,
                                  "difference": p.difference, "ci_low": lo, "ci_high": hi, "p": p.p_value})
    write_rows(OUT / "val_pairs.csv", pairs)
    lines += ["", "E − B 짝 비교 (300판):"]
    for p in pairs:
        if p["scenario"] != "all":
            continue
        lines.append(f"  시드 {p['seed']} {p['mode']:6s} {p['measure']:8s}: {p['difference']:+.1%} "
                     f"[{p['ci_low']:+.1%}, {p['ci_high']:+.1%}] {p['wins']}:{p['losses']} p={p['p']:.3f}")

    verdict = judge(table)
    if verdict:
        lines += ["", "판정 (PROGRESS.md 11/25 규칙, 결정적, 시드마다 E − B):"]
        lines += [f"  {k}: {v}" for k, v in verdict.items()]
        (OUT / "verdict.json").write_text(json.dumps(verdict, ensure_ascii=False, indent=1), encoding="utf-8")
    text = "\n".join(lines)
    (OUT / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


def judge(table: list[dict[str, Any]]) -> dict[str, Any]:
    """시드 1·2 모두 "E의 시간 초과 > B 이고 E의 성공 ≤ B"이면 마무리 근거. 아니면 세 시드 성공 방향을 본다."""
    whole = {t["method"]: t for t in table if t["scenario"] == "all"}
    need = [f"ppo@{arm}_s{s}_det" for s in SEEDS for arm in ("B", "E")]
    if any(m not in whole for m in need):
        return {}
    out: dict[str, Any] = {}
    closing, no_gain = [], []
    for s in SEEDS:
        b, e = whole[f"ppo@B_s{s}_det"], whole[f"ppo@E_s{s}_det"]
        more_timeouts = e["timeout"] > b["timeout"]
        no_success_gain = e["success"] <= b["success"]
        out[f"시드 {s}"] = (f"성공 {b['success']} → {e['success']} ({e['success'] - b['success']:+d}), "
                           f"시간 초과 {b['timeout']} → {e['timeout']} ({e['timeout'] - b['timeout']:+d}), "
                           f"사망 {b['death']} → {e['death']} ({e['death'] - b['death']:+d}) | "
                           f"시간 초과 늘었나 {'예' if more_timeouts else '아니오'}, 성공 이득 없나 {'예' if no_success_gain else '아니오'}")
        if s != 0:
            closing.append(more_timeouts and no_success_gain)
        no_gain.append(no_success_gain)
    if all(closing):
        out["판정"] = "E는 여기서 마무리할 근거가 있다 (새 시드 둘 다 시간 초과가 늘고 성공 이득이 없다)"
    elif all(no_gain):
        out["판정"] = "성공 이득은 세 시드 모두 없다. 시간 초과 방향은 시드마다 다르다 (마무리 여부는 사용자가 정함)"
    else:
        out["판정"] = "이번 규모에서 E의 효과는 불확실하다 (성공 차이의 방향이 시드마다 다르다)"
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("eval", "summary"))
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="eval: 시험 삼아 시나리오마다 앞의 몇 판만")
    args = parser.parse_args()
    workers = args.workers or max(1, (os.cpu_count() or 2) - 1)
    if args.command == "eval":
        cmd_eval(workers, args.limit)
    else:
        cmd_summary()


if __name__ == "__main__":
    main()
