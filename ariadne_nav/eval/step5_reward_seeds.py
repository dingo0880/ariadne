"""Step 5 시간 초과 보상 시드 비교 (11/25). 학습 시드 0·1·2마다 B(시간 초과 0)와 D(시간 초과 −10)를 짝지어 본다.

사용자 질문: 시드 0 방사능 100판에서 본 D의 성공 4판 증가(46 → 50)가 다른 시드에서도 나오는가, 사망도 함께 느는가.
판정 규칙은 PROGRESS.md 11/25 "평가 시점, 시간 초과 보상 시드 비교 준비"에 먼저 적었다.

- 주 평가: B·D의 `final.zip`(403,200 판단), 방사능 검증 판(2000000~2000099) 100판, 결정적.
- 보조 1: 같은 `final.zip`의 검증 판 300판 (세 학습 시나리오).
- 보조 2: 30만·35만·40만 저장본의 방사능 100판 (평균과 범위). 마지막 저장본은 40만과 갱신 한 번 차이라 평균에 넣지 않는다.
- 재현 확인: B `final.zip`은 11/25 시드 비교, B 30만·40만은 11/25 학습 곡선, D 시드 0 `final.zip`은 11/20 기록과
  끝·틱이 같아야 한다. 다르면 멈춘다.

실행 (PC):
  python -m ariadne_nav.eval.step5_reward_seeds eval
  python -m ariadne_nav.eval.step5_reward_seeds summary

결과: outputs/step5_reward_seeds/. 학습 저장본은 읽기만 한다. 비교 전용 판, 합격 판정용 판, 시험 판은 쓰지 않는다.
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
from ariadne_nav.eval.step5_recent import _by, _episode, _paired, _rates
from ariadne_nav.rl.settings import load_rl_config

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "step5_reward_seeds"
RUNS = ROOT / "outputs" / "rl"
SCENARIO = "radiation"
SEEDS = (0, 1, 2)
ARMS = ("B", "D")
# D의 관측은 B와 같고 보상만 다르다. 평가에는 각자의 학습 설정을 쓴다 (D 시드 0의 11/20 평가와 같게)
CONFIGS = {"B": "ppo_path_risk", "D": "ppo_split_timeout"}
RUN_NAMES = {"B": "split_B_separate_seed{s}", "D": "split_D_timeout_seed{s}"}
LATE = (("30만", "checkpoints/ppo_299970_steps.zip"), ("35만", "checkpoints/ppo_349965_steps.zip"),
        ("40만", "checkpoints/ppo_399960_steps.zip"))
# (기록 파일, 그 파일의 방법 이름 규칙). 방법 이름 → 예전 이름
OLD = {
    "seeds": ROOT / "outputs" / "step5_seeds" / "val_episodes.csv",
    "curve": ROOT / "outputs" / "step5_curve" / "episodes.csv",
    "split": ROOT / "outputs" / "step5_split" / "val_episodes.csv",
}


def methods() -> list[dict[str, Any]]:
    """평가할 것. 시드마다 끝 저장본(300판) 먼저, 그다음 후반 저장본(방사능만)."""
    out = []
    for s in SEEDS:
        for arm in ARMS:
            out.append({"method": f"ppo@{arm}_s{s}_끝_det", "arm": arm, "seed": s, "point": "끝", "all": True,
                        "model": RUNS / RUN_NAMES[arm].format(s=s) / "final.zip", "config": CONFIGS[arm]})
    for s in SEEDS:
        for arm in ARMS:
            for point, file in LATE:
                out.append({"method": f"ppo@{arm}_s{s}_{point}_det", "arm": arm, "seed": s, "point": point, "all": False,
                            "model": RUNS / RUN_NAMES[arm].format(s=s) / file, "config": CONFIGS[arm]})
    return out


def old_key(method: str) -> tuple[str, str] | None:
    """(기록 종류, 예전 방법 이름). 예전 기록이 없으면 None."""
    arm, seed, point = method.split("@")[1].split("_")[:3]
    if arm == "B" and point == "끝":
        return "seeds", f"ppo@B_{seed}_det"
    if arm == "B" and point in ("30만", "40만"):
        return "curve", method
    if arm == "D" and seed == "s0" and point == "끝":
        return "split", "ppo@D_final_det"
    return None


def cmd_eval(workers: int, limit: int | None) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "episodes.csv"
    done = Counter(r["method"] for r in read_rows(path))
    old = {kind: {(r["method"], r["scenario"], int(r["seed"])): (r["outcome"], int(r["ticks"])) for r in read_rows(p)}
           for kind, p in OLD.items()}
    for m in methods():
        method, model = m["method"], m["model"]
        if not model.exists():
            raise SystemExit(f"{method}: 저장본이 없습니다 ({model}). 학습이 끝났는지 확인하세요")
        cfg = load_rl_config(m["config"])
        base = boards(cfg, limit, role="validation")
        if not m["all"]:
            base = [b for b in base if b[0] == SCENARIO]
        if done.get(method, 0) == len(base):
            continue
        if done.get(method, 0):
            raise ValueError(f"{method}: 일부만 기록돼 있습니다. 그 줄을 지우고 다시 돌리세요")
        started = time.perf_counter()
        rows = run_pool([(method, s, seed, v, cfg["overrides"]) for s, seed, v in base], _episode, model, workers)
        key = old_key(method)
        mismatch = 0
        for row in rows:
            row.update(model=str(model), config=m["config"], boards="validation")
            before = old[key[0]].get((key[1], row["scenario"], row["seed"])) if key else None
            row["reproduced"] = "" if before is None else before == (row["outcome"], row["ticks"])
            mismatch += before is not None and before != (row["outcome"], row["ticks"])
        write_rows(path, rows, append=True)
        r = _rates([x for x in rows if x["scenario"] == SCENARIO])
        print(f"{method}: 방사능 성공 {r['success']} 사망 {r['death']} 시간 초과 {r['timeout']}, {len(rows)}판 "
              f"({time.perf_counter() - started:.0f}초)" + (f", 예전 기록과 다른 판 {mismatch}" if mismatch else ""), flush=True)
        if mismatch:
            raise SystemExit(f"{method}: 예전 평가와 결과가 다른 판이 {mismatch}개입니다. 멈추고 확인합니다")
    cmd_summary()


def kind(outcome: str) -> str:
    return "사망" if outcome.startswith("DEAD") else {"SUCCESS": "성공", "TIMEOUT": "시간 초과"}.get(outcome, "기타")


KINDS = ("성공", "사망", "시간 초과")
CHECKS = (
    ("성공", lambda r: r["outcome"] == "SUCCESS"),
    ("사망 안 함", lambda r: not r["outcome"].startswith("DEAD")),
    ("시간 초과 안 함", lambda r: r["outcome"] != "TIMEOUT"),
)


def judge(rad: dict[tuple[str, int], dict[str, Any]]) -> dict[str, Any]:
    """rad: (팔, 시드) → 방사능 끝 저장본 요약. 시드 1·2로 판정하고 시드 0은 함께 적는다."""
    if any((arm, s) not in rad for arm in ARMS for s in SEEDS):
        return {}
    out: dict[str, Any] = {}
    more, safe = {}, {}
    for s in SEEDS:
        b, d = rad[("B", s)], rad[("D", s)]
        more[s] = d["success"] > b["success"]
        safe[s] = d["death"] <= b["death"]
        out[f"시드 {s}"] = (f"성공 {b['success']} → {d['success']} ({d['success'] - b['success']:+d}), "
                           f"사망 {b['death']} → {d['death']} ({d['death'] - b['death']:+d}), "
                           f"시간 초과 {b['timeout']} → {d['timeout']} ({d['timeout'] - b['timeout']:+d}) | "
                           f"성공 늘었나 {'예' if more[s] else '아니오'}, 사망 늘지 않았나 {'예' if safe[s] else '아니오'}"
                           + (" (이미 본 시드, 판정에 안 씀)" if s == 0 else ""))
    new = [s for s in SEEDS if s != 0]
    if all(more[s] and safe[s] for s in new):
        out["판정"] = "시드 0에서 본 방향(성공 증가)이 새 시드 둘에서도 나왔고 사망은 늘지 않았다"
    elif all(more[s] for s in new):
        out["판정"] = "새 시드 둘 다 성공은 늘었지만 사망도 늘었다"
    else:
        out["판정"] = "시드 0의 성공 증가는 새 시드에서 재현되지 않았다"
    return out


def cmd_summary() -> None:
    rows = read_rows(OUT / "episodes.csv")
    if not rows:
        raise SystemExit("평가 기록이 없습니다. eval을 먼저 돌리세요")
    present = {r["method"] for r in rows}
    scenarios = list(dict.fromkeys(r["scenario"] for r in rows))
    table = []
    for m in methods():
        if m["method"] not in present:
            continue
        mine = [r for r in rows if r["method"] == m["method"]]
        for scope in ("all", *scenarios) if m["all"] else (SCENARIO,):
            sub = mine if scope == "all" else [r for r in mine if r["scenario"] == scope]
            table.append({"method": m["method"], "arm": m["arm"], "seed": m["seed"], "point": m["point"], "scenario": scope,
                          **_rates(sub), "not_reproduced": sum(r["reproduced"] == "False" for r in sub)})
    write_rows(OUT / "summary.csv", table)
    final = {(t["arm"], t["seed"], t["scenario"]): t for t in table if t["point"] == "끝"}

    lines = ["주: 방사능 검증 판 100판, 끝 저장본, 결정적 (성공 / 사망 / 시간 초과):"]
    for s in SEEDS:
        for arm in ARMS:
            t = final.get((arm, s, SCENARIO))
            if t:
                lines.append(f"  시드 {s} {arm}: {t['success']:3d} / {t['death']:3d} / {t['timeout']:3d}  "
                             f"맴돌기 {t['loop_share']:.1%}, 좁게 맴돈 시간 초과 {t['tight_timeouts']}"
                             + (f"  [예전 기록과 다름 {t['not_reproduced']}]" if t["not_reproduced"] else ""))

    pairs, moves = [], []
    for s in SEEDS:
        first, second = f"ppo@D_s{s}_끝_det", f"ppo@B_s{s}_끝_det"
        if first not in present or second not in present:
            continue
        a, b = _by(rows, first), _by(rows, second)
        for scope in (SCENARIO, "all", *[x for x in scenarios if x != SCENARIO]):
            keys = [k for k in a if scope == "all" or k[0] == scope]
            for label, good in CHECKS:
                p = _paired({k: a[k] for k in keys}, {k: b[k] for k in keys}, good)
                lo, hi = p.interval
                pairs.append({"seed": s, "first": first, "second": second, "scenario": scope, "measure": label,
                              "wins": p.wins, "losses": p.losses, "total": p.total, "difference": p.difference,
                              "ci_low": lo, "ci_high": hi, "p": p.p_value})
        count = Counter((kind(b[k]["outcome"]), kind(a[k]["outcome"])) for k in a if k[0] == SCENARIO)
        moves += [{"seed": s, "B": x, "D": y, "boards": count.get((x, y), 0)} for x in KINDS for y in KINDS]
    if pairs:
        write_rows(OUT / "pairs.csv", pairs)
        write_rows(OUT / "transitions.csv", moves)
        lines += ["", "D − B 짝 비교, 방사능 (판정에 안 씀):"]
        lines += [f"  시드 {p['seed']} {p['measure']:8s}: {p['difference']:+.0%} [{p['ci_low']:+.1%}, {p['ci_high']:+.1%}] "
                  f"{p['wins']}:{p['losses']} p={p['p']:.3f}" for p in pairs if p["scenario"] == SCENARIO]
        lines += ["", "판별 전환 B → D, 방사능 (행: B의 끝, 열: D의 끝, 성공 / 사망 / 시간 초과):"]
        for s in sorted({m["seed"] for m in moves}):
            for x in KINDS:
                cells = " / ".join(f"{next(m['boards'] for m in moves if m['seed'] == s and m['B'] == x and m['D'] == y):2d}"
                                   for y in KINDS)
                lines.append(f"  시드 {s} B {x:5s} → D {cells}")

    lines += ["", "보조 1: 검증 판 300판, 끝 저장본 (성공 / 사망 / 시간 초과):"]
    for s in SEEDS:
        for arm in ARMS:
            t = final.get((arm, s, "all"))
            if not t:
                continue
            per = ", ".join(f"{NAMES.get(sc, sc)} {final[(arm, s, sc)]['success']}/{final[(arm, s, sc)]['death']}/"
                            f"{final[(arm, s, sc)]['timeout']}" for sc in scenarios)
            lines.append(f"  시드 {s} {arm}: {t['success']} / {t['death']} / {t['timeout']}  ({per})")
    for p in pairs:
        if p["scenario"] == "all" and p["measure"] == "성공":
            lines.append(f"  시드 {p['seed']} D − B 성공 (300판): {p['difference']:+.1%} [{p['ci_low']:+.1%}, {p['ci_high']:+.1%}] "
                         f"{p['wins']}:{p['losses']} p={p['p']:.3f}")

    late_rows = []
    lines += ["", "보조 2: 방사능 100판, 30만·35만·40만 저장본 (성공 / 사망 / 시간 초과, 평균과 범위):"]
    for s in SEEDS:
        for arm in ARMS:
            late = [t for t in table if t["arm"] == arm and t["seed"] == s and t["point"] in dict(LATE)]
            if len(late) != len(LATE):
                continue
            row = {"arm": arm, "seed": s}
            text = []
            for key in ("success", "death", "timeout"):
                v = [t[key] for t in late]
                row.update({f"{key}_mean": float(np.mean(v)), f"{key}_min": min(v), f"{key}_max": max(v)})
                text.append(f"{np.mean(v):.1f} ({min(v)}~{max(v)})")
            late_rows.append(row)
            lines.append(f"  시드 {s} {arm}: " + " / ".join(text) + "  [" + ", ".join(
                f"{t['point']} {t['success']}/{t['death']}/{t['timeout']}" for t in late) + "]")
    if late_rows:
        write_rows(OUT / "late.csv", late_rows)

    rad = {(arm, s): final[(arm, s, SCENARIO)] for arm in ARMS for s in SEEDS if (arm, s, SCENARIO) in final}
    verdict = judge(rad)
    if verdict:
        lines += ["", "판정 (PROGRESS.md 11/25 규칙, 방사능 100판, 끝 저장본, 시드 1·2):"]
        lines += [f"  {k}: {v}" for k, v in verdict.items()]
        (OUT / "verdict.json").write_text(json.dumps(verdict, ensure_ascii=False, indent=1), encoding="utf-8")
    text = "\n".join(lines)
    (OUT / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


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
