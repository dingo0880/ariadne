"""Step 5 체력 변화 입력 실험 H (11/26). 학습은 `rl/train.py --config ppo_split_hpchange --init-pad-new-inputs`로 한다.

H = B(추출기 분리형, 시간 초과 0) + 관측의 내 상태(self) 맨 뒤에 직전 판단 대비 체력 변화 하나 (CLAUDE.md 9장).
판정 규칙은 PROGRESS.md 11/26 "체력 변화 입력 실험 H 준비"에 먼저 적었다. 채택 기준은 CLAUDE.md 11장이다.

- 평가: 시드 0·1·2의 H `final.zip`을 혼합 검증 판(2000000~2000099, 세 학습 시나리오 300판)에서 결정적으로.
- B: 11/25 시드 비교 기록(`ppo@B_s{s}_det`, 11/25에 재현 확인)과 판마다 짝짓는다.
- 비교 전용 판, 합격 판정용 판, 시험 판은 쓰지 않는다.

실행 (PC):
  python -m ariadne_nav.eval.step5_hp_change eval
  python -m ariadne_nav.eval.step5_hp_change summary

결과: outputs/step5_hp_change/. 학습 저장본은 읽기만 한다.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from ariadne_nav.eval.report import Paired
from ariadne_nav.eval.step5_diag import NAMES, boards, read_rows, run_pool, write_rows
from ariadne_nav.eval.step5_recent import _episode
from ariadne_nav.rl.settings import load_rl_config

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "step5_hp_change"
RUNS = ROOT / "outputs" / "rl"
SEEDS = (0, 1, 2)
CONFIG = "ppo_split_hpchange"
B_RECORDS = ROOT / "outputs" / "step5_seeds" / "val_episodes.csv"
SCENARIOS = ("retreat", "radiation", "cqb")
KINDS = ("성공", "사망", "시간 초과")
BOOT = 10_000
BOOT_SEED = 20261126


def methods() -> list[dict[str, Any]]:
    return [{"method": f"ppo@H_s{s}_det", "seed": s, "model": RUNS / f"split_H_hpchange_seed{s}" / "final.zip"}
            for s in SEEDS]


def kind(outcome: str) -> str:
    return "사망" if outcome.startswith("DEAD") else {"SUCCESS": "성공", "TIMEOUT": "시간 초과"}.get(outcome, "기타")


def cmd_eval(workers: int, limit: int | None) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "episodes.csv"
    done = Counter(r["method"] for r in read_rows(path))
    cfg = load_rl_config(CONFIG)
    base = boards(cfg, limit, role="validation")
    for m in methods():
        if not m["model"].exists():
            raise SystemExit(f"{m['method']}: 저장본이 없습니다 ({m['model']}). 학습이 끝났는지 확인하세요")
        if done.get(m["method"], 0) == len(base):
            continue
        if done.get(m["method"], 0):
            raise ValueError(f"{m['method']}: 일부만 기록돼 있습니다. 그 줄을 지우고 다시 돌리세요")
        started = time.perf_counter()
        rows = run_pool([(m["method"], s, seed, v, cfg["overrides"]) for s, seed, v in base], _episode, m["model"], workers)
        for row in rows:
            row.update(model=str(m["model"]), config=CONFIG, boards="validation")
        write_rows(path, rows, append=True)
        c = Counter(kind(r["outcome"]) for r in rows)
        print(f"{m['method']}: 성공 {c['성공']} 사망 {c['사망']} 시간 초과 {c['시간 초과']}, {len(rows)}판 "
              f"({time.perf_counter() - started:.0f}초)", flush=True)
    cmd_summary()


# 요약 ---------------------------------------------------------------------------------


def pair_stats(pairs: list[tuple[str, str]]) -> dict[str, Any]:
    """pairs: [(B의 끝, H의 끝)] (kind 값). 얻은 성공·잃은 성공·증감·전환."""
    move = Counter(pairs)
    out: dict[str, Any] = {"boards": len(pairs)}
    for k in KINDS:
        out[f"B_{k}"] = sum(b == k for b, _ in pairs)
        out[f"H_{k}"] = sum(h == k for _, h in pairs)
        out[f"d_{k}"] = out[f"H_{k}"] - out[f"B_{k}"]
    out["얻은 성공"] = sum(h == "성공" and b != "성공" for b, h in pairs)
    out["잃은 성공"] = sum(b == "성공" and h != "성공" for b, h in pairs)
    out["순이득"] = out["얻은 성공"] - out["잃은 성공"]
    out["B 사망 → H 도착"] = move[("사망", "성공")]
    out["B 도착 → H 시간 초과"] = move[("성공", "시간 초과")]
    out["전환"] = {f"{b}→{h}": move[(b, h)] for b in KINDS for h in KINDS}
    return out


def judge(per_seed: dict[int, dict[str, Any]], total: dict[str, Any]) -> dict[str, Any]:
    """PROGRESS.md 11/26 규칙. 시드마다 성공 > B, 사망 ≤ B. 합에서 만족하고 시드 2개 이상 만족하면 통과."""
    ok = {s: st["H_성공"] > st["B_성공"] and st["H_사망"] <= st["B_사망"] for s, st in per_seed.items()}
    whole = total["H_성공"] > total["B_성공"] and total["H_사망"] <= total["B_사망"]
    n = sum(ok.values())
    if whole and n >= 2:
        text = "채택 기준을 통과했다"
    elif whole:
        text = "합에서는 통과했지만 시드별로 엇갈린다 (불확실)"
    else:
        text = "채택 기준을 통과하지 못했다"
    return {"시드별 만족": {str(s): v for s, v in ok.items()}, "세 시드 합 만족": whole, "판정": text}


def map_bootstrap(diffs: dict[Any, float], reps: int = BOOT, seed: int = BOOT_SEED) -> tuple[float, float, float]:
    """지도별 재표집. diffs: 지도 → (세 시드의 H 성공 − B 성공)의 평균. 성공률 차이와 95% 구간."""
    values = np.array(list(diffs.values()), dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(reps, len(values)))
    boot = values[idx].mean(axis=1)
    return float(values.mean()), float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))


def _table_line(name: str, st: dict[str, Any]) -> str:
    return (f"| {name} | {st['B 사망 → H 도착']} | {st['B 도착 → H 시간 초과']} | {st['얻은 성공']} | {st['잃은 성공']} | "
            f"{st['순이득']:+d} | {st['B_성공']} → {st['H_성공']} | {st['B_사망']} → {st['H_사망']} ({st['d_사망']:+d}) | "
            f"{st['B_시간 초과']} → {st['H_시간 초과']} ({st['d_시간 초과']:+d}) |")


HEAD = ("| 묶음 | B 사망 → H 도착 | B 도착 → H 시간 초과 | 얻은 성공 | 잃은 성공 | 순이득 | 성공 B → H | 사망 B → H | 시간 초과 B → H |\n"
        "|---|---|---|---|---|---|---|---|---|")


def cmd_summary() -> None:
    rows = read_rows(OUT / "episodes.csv")
    if not rows:
        raise SystemExit("평가 기록이 없습니다. eval을 먼저 돌리세요")
    b_rows = read_rows(B_RECORDS)
    lines = ["체력 변화 입력 실험 H, 혼합 검증 판 300판, 마지막 저장본, 결정적. B는 11/25 기록과 짝짓는다."]
    per_seed: dict[int, dict[str, Any]] = {}
    table: list[dict[str, Any]] = []
    all_pairs: list[tuple[str, str]] = []
    by_map: dict[tuple[str, str], list[float]] = {}
    loops: dict[int, tuple[float, float]] = {}
    present = [s for s in SEEDS if any(r["method"] == f"ppo@H_s{s}_det" for r in rows)]
    lines += ["\n## 시드별 (세 시나리오 합)", HEAD]
    scen_pairs: dict[str, list[tuple[str, str]]] = {sc: [] for sc in SCENARIOS}
    for s in present:
        h = {(r["scenario"], r["seed"]): r for r in rows if r["method"] == f"ppo@H_s{s}_det"}
        b = {(r["scenario"], r["seed"]): r for r in b_rows if r["method"] == f"ppo@B_s{s}_det"}
        if set(h) != set(b):
            raise ValueError(f"시드 {s}: H와 B의 판이 다릅니다")
        pairs = [(kind(b[k]["outcome"]), kind(h[k]["outcome"])) for k in sorted(h)]
        st = pair_stats(pairs)
        p = Paired(st["얻은 성공"], st["잃은 성공"], st["boards"])
        lo, hi = p.interval
        st["McNemar"] = f"{p.difference:+.1%} [{lo:+.1%}, {hi:+.1%}] p={p.p_value:.3f}"
        per_seed[s] = st
        lines.append(_table_line(f"시드 {s}", st))
        table.append({"seed": s, "scenario": "all", **{k: v for k, v in st.items() if k != "전환"}})
        all_pairs += pairs
        loops[s] = (float(np.mean([float(b[k]["loop_share"]) for k in h])), float(np.mean([float(h[k]["loop_share"]) for k in h])))
        for k in sorted(h):
            by_map.setdefault(k, []).append(float(h[k]["outcome"] == "SUCCESS") - float(b[k]["outcome"] == "SUCCESS"))
            scen_pairs[k[0]].append((kind(b[k]["outcome"]), kind(h[k]["outcome"])))
        for sc in SCENARIOS:
            sub = [(kind(b[k]["outcome"]), kind(h[k]["outcome"])) for k in sorted(h) if k[0] == sc]
            table.append({"seed": s, "scenario": sc, **{k: v for k, v in pair_stats(sub).items() if k != "전환"}})
    total = pair_stats(all_pairs)
    lines.append(_table_line("세 시드 합", total))
    lines.append("\n성공 짝 비교 (시드별 McNemar, 판정에 안 씀): " + "; ".join(f"시드 {s} {per_seed[s]['McNemar']}" for s in present))
    if len(present) == len(SEEDS):
        diffs = {k: float(np.mean(v)) for k, v in by_map.items()}
        d, lo, hi = map_bootstrap(diffs)
        rad = {k: v for k, v in diffs.items() if k[0] == "radiation"}
        rd, rlo, rhi = map_bootstrap(rad)
        lines.append(f"지도별 재표집 (세 시드 묶음, {BOOT}번): 혼합 {d:+.1%} [{lo:+.1%}, {hi:+.1%}], 방사능 {rd:+.1%} [{rlo:+.1%}, {rhi:+.1%}]")
        total["지도별 재표집"] = {"혼합": [d, lo, hi], "방사능": [rd, rlo, rhi]}
    lines.append("맴돌기 판단 비율 B → H: " + "; ".join(f"시드 {s} {loops[s][0]:.1%} → {loops[s][1]:.1%}" for s in present))
    lines += ["\n## 시나리오별 (세 시드 합)", HEAD]
    for sc in SCENARIOS:
        lines.append(_table_line(NAMES[sc], pair_stats(scen_pairs[sc])))
    lines += ["\n## 시나리오 × 시드", HEAD]
    for t in table:
        if t["scenario"] != "all":
            lines.append(_table_line(f"{NAMES[t['scenario']]} 시드 {t['seed']}", t))
    lines.append("\n## 전환 (세 시드 합, B → H): " + ", ".join(f"{k} {v}" for k, v in total["전환"].items()))
    for s in present:
        lines.append(f"- 시드 {s}: " + ", ".join(f"{k} {v}" for k, v in per_seed[s]["전환"].items()))
    verdict: dict[str, Any] = {"시드별": per_seed, "세 시드 합": total}
    if len(present) == len(SEEDS):
        verdict.update(judge(per_seed, total))
        lines.append(f"\n## 판정 (PROGRESS.md 11/26 규칙): {verdict['판정']}")
        lines.append(f"- 시드별 만족 (성공 > B, 사망 ≤ B): {verdict['시드별 만족']}, 세 시드 합 만족: {verdict['세 시드 합 만족']}")
    write_rows(OUT / "summary.csv", table)
    text = "\n".join(lines)
    print(text)
    (OUT / "summary.txt").write_text(text + "\n", encoding="utf-8")
    (OUT / "verdict.json").write_text(json.dumps(verdict, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=("eval", "summary"))
    parser.add_argument("--workers", type=int, default=max(1, (__import__("os").cpu_count() or 2) - 1))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    if args.cmd == "eval":
        cmd_eval(args.workers, args.limit)
    else:
        cmd_summary()


if __name__ == "__main__":
    main()
