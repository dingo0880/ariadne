"""Step 5 B 학습 곡선 (11/25). B(추출기 분리형) 학습 시드 0·1·2의 중간 저장본을 방사능 검증 판에서 결정적으로 본다.

사용자 질문: B 시드 2(결정적 성공 109)는 학습 내내 낮았나, 마지막 저장본에서 떨어졌나.
판정 규칙은 PROGRESS.md 11/25 "E 정리, B 학습 곡선 확인 준비"에 먼저 적었다.

- 판: 방사능 검증 판(2000000~2000099) 100판만. 다른 시나리오와 다른 판 종류는 쓰지 않는다.
- 저장본: 10만·20만·30만·40만 판단 (`checkpoints/ppo_{99990,199980,299970,399960}_steps.zip`).
  가장 잘 나온 것을 고르지 않는다.
- `final.zip`(403,200 판단)은 재현 확인용이다. 11/25 시드 비교 기록과 끝·틱이 같아야 한다. 판정에는 쓰지 않는다.

실행 (PC):
  python -m ariadne_nav.eval.step5_curve eval      # 평가 뒤 summary까지
  python -m ariadne_nav.eval.step5_curve summary

결과: outputs/step5_curve/. 학습 저장본은 읽기만 한다.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any

from ariadne_nav.eval.step5_diag import boards, read_rows, run_pool, write_rows
from ariadne_nav.eval.step5_recent import _by, _episode, _paired, _rates
from ariadne_nav.rl.settings import load_rl_config

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "step5_curve"
RUNS = ROOT / "outputs" / "rl"
OLD = ROOT / "outputs" / "step5_seeds" / "val_episodes.csv"
SCENARIO = "radiation"
SEEDS = (0, 1, 2)
CONFIG = "ppo_path_risk"  # B의 관측 설정 (경로 위험까지). step5_seeds와 같다
# (이름에 쓰는 판단 수, 저장본 파일). 마지막은 재현 확인용
POINTS = (("10만", "checkpoints/ppo_99990_steps.zip"), ("20만", "checkpoints/ppo_199980_steps.zip"),
          ("30만", "checkpoints/ppo_299970_steps.zip"), ("40만", "checkpoints/ppo_399960_steps.zip"),
          ("끝", "final.zip"))
CURVE = tuple(p for p, _ in POINTS[:-1])


def methods() -> list[tuple[str, Path, int, str]]:
    """(방법 이름, 저장본, 학습 시드, 시점). 시드마다 시점 순서대로."""
    return [(f"ppo@B_s{s}_{point}_det", RUNS / f"split_B_separate_seed{s}" / file, s, point)
            for s in SEEDS for point, file in POINTS]


def old_name(method: str) -> str | None:
    """끝 저장본만 11/25 시드 비교 기록이 있다."""
    return method.replace("_끝_det", "_det") if "_끝_" in method else None


def cmd_eval(workers: int, limit: int | None) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "episodes.csv"
    done = Counter(r["method"] for r in read_rows(path))
    old = {(r["method"], int(r["seed"])): (r["outcome"], int(r["ticks"]))
           for r in read_rows(OLD) if r["scenario"] == SCENARIO}
    cfg = load_rl_config(CONFIG)
    base = [b for b in boards(cfg, limit, role="validation") if b[0] == SCENARIO]
    for method, model, _, _ in methods():
        if not model.exists():
            raise SystemExit(f"{method}: 저장본이 없습니다 ({model})")
        if done.get(method, 0) == len(base):
            continue
        if done.get(method, 0):
            raise ValueError(f"{method}: 일부만 기록돼 있습니다. 그 줄을 지우고 다시 돌리세요")
        started = time.perf_counter()
        rows = run_pool([(method, s, seed, v, cfg["overrides"]) for s, seed, v in base], _episode, model, workers)
        mismatch = 0
        for row in rows:
            row["model"] = str(model)
            row["config"] = CONFIG
            row["boards"] = "validation"
            key = old_name(method)
            before = old.get((key, row["seed"])) if key else None
            row["reproduced"] = "" if before is None else before == (row["outcome"], row["ticks"])
            mismatch += before is not None and before != (row["outcome"], row["ticks"])
        write_rows(path, rows, append=True)
        r = _rates(rows)
        print(f"{method}: 성공 {r['success']} 사망 {r['death']} 시간 초과 {r['timeout']} ({time.perf_counter() - started:.0f}초)"
              + (f", 예전 기록과 다른 판 {mismatch}" if mismatch else ""), flush=True)
        if mismatch:
            raise SystemExit(f"{method}: 예전 평가와 결과가 다른 판이 {mismatch}개입니다. 멈추고 확인합니다")
    cmd_summary()


def shape(curve: list[dict[str, Any]]) -> str:
    """시점 순서대로 놓인 성공 수에서 곡선 모양. PROGRESS.md 11/25 규칙."""
    succ = [c["success"] for c in curve]
    if max(succ[:-1]) > succ[-1]:
        return "좋아졌다가 떨어짐"
    return "늘어남" if succ[-1] > succ[0] else "그대로"


def judge(table: list[dict[str, Any]]) -> dict[str, Any]:
    """세 시드 모두 (성공이 늘어남, 40만 사망 ≤ 10만 사망)이면 학습량을 늘려 볼 근거가 있다."""
    out: dict[str, Any] = {}
    ok = []
    for s in SEEDS:
        curve = [t for t in table if t["seed"] == s and t["point"] in CURVE]
        if [c["point"] for c in curve] != list(CURVE):
            return {}
        form = shape(curve)
        fewer_deaths = curve[-1]["death"] <= curve[0]["death"]
        ok.append(form == "늘어남" and fewer_deaths)
        out[f"시드 {s}"] = (" → ".join(f"{c['success']}" for c in curve) + " (성공), "
                           + " → ".join(f"{c['death']}" for c in curve) + " (사망), "
                           + " → ".join(f"{c['timeout']}" for c in curve) + " (시간 초과) | "
                           f"모양 {form}, 40만 사망 ≤ 10만 사망 {'예' if fewer_deaths else '아니오'}")
    if all(ok):
        out["판정"] = "B의 학습량을 한 단계 늘려 볼 근거가 있다 (세 시드 모두 후반으로 갈수록 성공이 늘고 사망이 늘지 않았다)"
    else:
        out["판정"] = "40만 시점의 숫자만으로 학습 연장을 정할 근거는 약하다. 어느 시점의 모델을 평가할지부터 정한다"
    return out


def cmd_summary() -> None:
    rows = read_rows(OUT / "episodes.csv")
    if not rows:
        raise SystemExit("평가 기록이 없습니다. eval을 먼저 돌리세요")
    present = {r["method"] for r in rows}
    table = []
    for method, model, s, point in methods():
        if method not in present:
            continue
        mine = [r for r in rows if r["method"] == method]
        t = {"method": method, "seed": s, "point": point, "model": model.name, **_rates(mine),
             "not_reproduced": sum(r["reproduced"] == "False" for r in mine) if point == "끝" else ""}
        table.append(t)
    write_rows(OUT / "summary.csv", table)

    lines = ["방사능 검증 판 100판, 결정적 (성공 / 사망 / 시간 초과, 맴돌기 판단 비율):"]
    for s in SEEDS:
        lines.append(f"  시드 {s}:")
        for t in table:
            if t["seed"] != s:
                continue
            lines.append(f"    {t['point']:>3s} ({t['model']}): {t['success']:3d} / {t['death']:3d} / {t['timeout']:3d}  "
                         f"맴돌기 {t['loop_share']:.1%}, 좁게 맴돈 시간 초과 {t['tight_timeouts']}"
                         + (f"  [재현 확인: 다른 판 {t['not_reproduced']}]" if t["point"] == "끝" else ""))

    pairs = []
    for s in SEEDS:
        first, second = f"ppo@B_s{s}_40만_det", f"ppo@B_s{s}_10만_det"
        if first not in present or second not in present:
            continue
        a, b = _by(rows, first), _by(rows, second)
        for label, good in (("성공", lambda r: r["outcome"] == "SUCCESS"),
                            ("사망 안 함", lambda r: not r["outcome"].startswith("DEAD")),
                            ("시간 초과 안 함", lambda r: r["outcome"] != "TIMEOUT")):
            p = _paired(a, b, good)
            lo, hi = p.interval
            pairs.append({"seed": s, "first": first, "second": second, "measure": label, "wins": p.wins,
                          "losses": p.losses, "total": p.total, "difference": p.difference,
                          "ci_low": lo, "ci_high": hi, "p": p.p_value})
    if pairs:
        write_rows(OUT / "pairs.csv", pairs)
        lines += ["", "40만 − 10만 짝 비교 (판정에 안 씀):"]
        lines += [f"  시드 {p['seed']} {p['measure']:8s}: {p['difference']:+.0%} [{p['ci_low']:+.1%}, {p['ci_high']:+.1%}] "
                  f"{p['wins']}:{p['losses']} p={p['p']:.3f}" for p in pairs]

    verdict = judge(table)
    if verdict:
        lines += ["", "판정 (PROGRESS.md 11/25 규칙):"]
        lines += [f"  {k}: {v}" for k, v in verdict.items()]
        (OUT / "verdict.json").write_text(json.dumps(verdict, ensure_ascii=False, indent=1), encoding="utf-8")
    text = "\n".join(lines)
    (OUT / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("eval", "summary"))
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="eval: 시험 삼아 앞의 몇 판만")
    args = parser.parse_args()
    workers = args.workers or max(1, (os.cpu_count() or 2) - 1)
    if args.command == "eval":
        cmd_eval(workers, args.limit)
    else:
        cmd_summary()


if __name__ == "__main__":
    main()
