"""Step 5 B 300만 판단 이어 학습 평가 (11/27). 학습은 `rl/train.py --resume`으로 했다.

판정 규칙은 PROGRESS.md 11/27 "B 300만 판단 이어 학습"에 학습 전에 적었다. 채택 기준은 CLAUDE.md 11장이다.

- 주 판정: 시드마다 300만 마지막 저장본(split_B_3m_seed{s}/final.zip)과 40만 B(split_B_separate_seed{s}/final.zip)를
  혼합 검증 판(2000000~2000099, 300판)에서 결정적으로 짝지어 비교한다. 40만 B는 11/25 기록을 쓴다.
- 검증 최고 저장본 (보조): 저장본 전부와 마지막 저장본을 혼합 검증 판에서 재서 성공이 가장 많은 것을 고른다
  (같으면 사망이 적은 것, 그다음 판단 수가 작은 것). best.zip·best.json으로 보관한다.
  고르는 데 쓰지 않은 비교 전용 판(2000100~2000199)에서 Greedy·40만 B·300만 마지막·검증 최고를 짝지어 본다.
- 시험 판, 합격 판정용 판은 쓰지 않는다.

실행 (PC, 학습이 끝난 뒤):
  python -m ariadne_nav.eval.step5_long curve      # 저장본마다 혼합 검증 판 (시드마다 약 80분)
  python -m ariadne_nav.eval.step5_long select     # 검증 최고 저장본 고르기
  python -m ariadne_nav.eval.step5_long compare    # 비교 전용 판 보조 평가
  python -m ariadne_nav.eval.step5_long summary
결과: outputs/step5_long/. 학습 저장본은 읽기만 하고, best.zip·best.json만 새로 쓴다.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from ariadne_nav.eval.report import Paired
from ariadne_nav.eval.step5_diag import NAMES, boards, checkpoint_list, read_rows, run_pool, write_rows
from ariadne_nav.eval.step5_hp_change import map_bootstrap
from ariadne_nav.eval.step5_recent import _episode
from ariadne_nav.rl.settings import load_rl_config

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "step5_long"
RUNS = ROOT / "outputs" / "rl"
CONFIG = "ppo_path_risk"  # B와 같은 관측 설정 (평가용)
SEEDS = (0, 1, 2)
SCENARIOS = ("retreat", "radiation", "cqb")
VAL_B40 = ROOT / "outputs" / "step5_seeds" / "val_episodes.csv"  # ppo@B_s{s}_det (11/25)
VAL_GREEDY = ROOT / "outputs" / "step5_split" / "val_episodes.csv"  # greedy (11/12)
OLD_COMPARE = {
    "greedy": (ROOT / "outputs" / "step5_recent" / "compare_episodes.csv", "greedy"),
    "ppo@B40_s0_det": (ROOT / "outputs" / "step5_recent" / "compare_episodes.csv", "ppo@B_final_det"),
}


def run_dir(seed: int) -> Path:
    """시드의 첫 구간 폴더. 검증 최고 저장본(best.zip·best.json)도 여기에 둔다."""
    return RUNS / f"split_B_3m_seed{seed}"


def segments(seed: int) -> list[Path]:
    """학습 구간 폴더들. 끊긴 학습을 마지막 저장본에서 다시 이은 구간은 `_part2`, `_part3`... (11/28)."""
    # 같은 이름의 로그 파일(`..._part2.log`)은 빼고 폴더만 (11/28 버그 수정)
    return [run_dir(seed)] + sorted(p for p in RUNS.glob(f"split_B_3m_seed{seed}_part*") if p.is_dir())


def final_path(seed: int) -> Path:
    return segments(seed)[-1] / "final.zip"


def checkpoint_items(seed: int) -> list[tuple[str, int, Path]]:
    """모든 구간의 저장본을 판단 수 순서로. 다음 구간이 이어 받은 시점 뒤의 저장본(버려진 구간)은 뺀다."""
    segs = segments(seed)
    items: list[tuple[str, int, Path]] = []
    for i, seg in enumerate(segs):
        cut = None
        if i + 1 < len(segs):
            cut = int(json.loads((segs[i + 1] / "run.json").read_text(encoding="utf-8"))["resume"]["num_timesteps"])
        for name, steps, path in checkpoint_list(seg):
            if cut is not None and (name == "final" or steps > cut):
                continue
            items.append((name, steps, path))
    return sorted(items, key=lambda x: x[1])


def b40(seed: int) -> Path:
    return RUNS / f"split_B_separate_seed{seed}" / "final.zip"


def kind(outcome: str) -> str:
    return "사망" if outcome.startswith("DEAD") else {"SUCCESS": "성공", "TIMEOUT": "시간 초과"}.get(outcome, "기타")


def _run(tasks_of, method: str, model: Path | None, role: str, path: Path, workers: int) -> list[dict[str, Any]]:
    cfg = load_rl_config(CONFIG)
    base = boards(cfg, role=role)
    rows = run_pool([(method, s, seed, v, cfg["overrides"]) for s, seed, v in base], _episode, model, workers)
    for r in rows:
        r.update(model=str(model) if model else "", boards=role, **tasks_of)
    write_rows(path, rows, append=True)
    return rows


# 1. 저장본마다 혼합 검증 판 -----------------------------------------------------------------


def cmd_curve(workers: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "val_checkpoints.csv"
    done = Counter(r["method"] for r in read_rows(path))
    for s in SEEDS:
        last = segments(s)[-1]
        info = json.loads((last / "run.json").read_text(encoding="utf-8"))
        if info.get("status") != "complete":
            raise SystemExit(f"시드 {s}: 학습이 끝나지 않았습니다 ({last.name}: {info.get('status')})")
        for name, steps, model in checkpoint_items(s):
            method = f"ppo@B3m_s{s}_{'final' if name == 'final' else steps}_det"
            if done.get(method, 0) == 300:
                continue
            if done.get(method, 0):
                raise ValueError(f"{method}: 일부만 기록돼 있습니다")
            started = time.perf_counter()
            rows = _run({"seed_run": s, "steps": steps, "point": name}, method, model, "validation", path, workers)
            c = Counter(kind(r["outcome"]) for r in rows)
            print(f"{method}: 성공 {c['성공']} 사망 {c['사망']} 시간 초과 {c['시간 초과']} ({time.perf_counter() - started:.0f}초)", flush=True)


# 2. 검증 최고 저장본 ----------------------------------------------------------------------


def pick_best(rows: list[dict[str, str]]) -> dict[str, Any]:
    """(성공 많음, 사망 적음, 판단 수 작음) 순서로 고른다."""
    by: dict[str, dict[str, Any]] = {}
    for r in rows:
        b = by.setdefault(r["method"], {"method": r["method"], "steps": int(r["steps"]), "point": r["point"],
                                         "model": r["model"], "성공": 0, "사망": 0, "시간 초과": 0, "boards": 0})
        b[kind(r["outcome"])] += 1
        b["boards"] += 1
    return min(by.values(), key=lambda b: (-b["성공"], b["사망"], b["steps"]))


def cmd_select() -> None:
    rows = read_rows(OUT / "val_checkpoints.csv")
    for s in SEEDS:
        mine = [r for r in rows if r["seed_run"] == str(s)]
        best = pick_best(mine)
        run = run_dir(s)
        shutil.copyfile(best["model"], run / "best.zip")
        best["copied_to"] = str(run / "best.zip")
        best["rule"] = "혼합 검증 판 300판 성공 최다, 같으면 사망 최소, 그다음 판단 수 최소 (PROGRESS.md 11/27)"
        (run / "best.json").write_text(json.dumps(best, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"시드 {s}: 검증 최고 {best['point']} ({best['steps']} 판단) 성공 {best['성공']} 사망 {best['사망']} 시간 초과 {best['시간 초과']}")


# 3. 비교 전용 판 보조 평가 -------------------------------------------------------------------


def compare_methods() -> list[tuple[str, Path | None]]:
    out: list[tuple[str, Path | None]] = [("greedy", None)]
    for s in SEEDS:
        out += [(f"ppo@B40_s{s}_det", b40(s)), (f"ppo@B3m_s{s}_final_det", final_path(s)),
                (f"ppo@B3m_s{s}_best_det", run_dir(s) / "best.zip")]
    return out


def cmd_compare(workers: int) -> None:
    path = OUT / "compare_episodes.csv"
    done = Counter(r["method"] for r in read_rows(path))
    for method, model in compare_methods():
        if model is not None and not model.exists():
            raise SystemExit(f"{method}: 저장본이 없습니다 ({model}). select를 먼저 돌리세요")
        if done.get(method, 0) == 300:
            continue
        started = time.perf_counter()
        rows = _run({}, method, model, "compare", path, workers)
        mism = ""
        if method in OLD_COMPARE:
            file, name = OLD_COMPARE[method]
            old = {(r["scenario"], int(r["seed"])): (r["outcome"], int(r["ticks"])) for r in read_rows(file) if r["method"] == name}
            bad = sum(old[(r["scenario"], r["seed"])] != (r["outcome"], r["ticks"]) for r in rows)
            mism = f", 예전 기록과 다른 판 {bad}"
            if bad:
                raise SystemExit(f"{method}: 예전 비교 전용 판 기록과 다른 판이 {bad}개입니다. 멈추고 확인합니다")
        c = Counter(kind(r["outcome"]) for r in rows)
        print(f"{method}: 성공 {c['성공']} 사망 {c['사망']} 시간 초과 {c['시간 초과']} ({time.perf_counter() - started:.0f}초){mism}", flush=True)


# 4. 요약 ---------------------------------------------------------------------------------


def _by(rows: list[dict[str, str]], method: str) -> dict[tuple[str, str], dict[str, str]]:
    return {(r["scenario"], str(r["seed"])): r for r in rows if r["method"] == method}


def pair(new: dict, old: dict) -> dict[str, Any]:
    if set(new) != set(old):
        raise ValueError("판이 다릅니다")
    pairs = [(kind(old[k]["outcome"]), kind(new[k]["outcome"])) for k in sorted(new)]
    out: dict[str, Any] = {"boards": len(pairs)}
    for k in ("성공", "사망", "시간 초과"):
        out[f"old_{k}"] = sum(a == k for a, _ in pairs)
        out[f"new_{k}"] = sum(b == k for _, b in pairs)
    out["얻은 성공"] = sum(b == "성공" and a != "성공" for a, b in pairs)
    out["잃은 성공"] = sum(a == "성공" and b != "성공" for a, b in pairs)
    p = Paired(out["얻은 성공"], out["잃은 성공"], len(pairs))
    lo, hi = p.interval
    out["짝 비교"] = f"{p.difference:+.1%} [{lo:+.1%}, {hi:+.1%}] p={p.p_value:.3f}"
    out["loop_old"] = float(np.mean([float(old[k].get("loop_share") or 0) for k in new]))
    out["loop_new"] = float(np.mean([float(new[k].get("loop_share") or 0) for k in new]))
    return out


def judge(per_seed: dict[int, dict[str, Any]], total: dict[str, Any]) -> dict[str, Any]:
    """PROGRESS.md 11/27 규칙. 시드마다 성공 > 40만, 사망 ≤ 40만. 합에서 만족하고 시드 2개 이상이면 통과."""
    ok = {s: st["new_성공"] > st["old_성공"] and st["new_사망"] <= st["old_사망"] for s, st in per_seed.items()}
    whole = total["new_성공"] > total["old_성공"] and total["new_사망"] <= total["old_사망"]
    if whole and sum(ok.values()) >= 2:
        text = "채택 기준을 통과했다"
    elif whole:
        text = "합에서는 통과했지만 시드별로 엇갈린다 (불확실)"
    else:
        text = "채택 기준을 통과하지 못했다"
    return {"시드별 만족": {str(s): v for s, v in ok.items()}, "세 시드 합 만족": whole, "판정": text}


def _sum(stats: list[dict[str, Any]]) -> dict[str, Any]:
    keys = [k for k in stats[0] if isinstance(stats[0][k], int)]
    return {k: sum(st[k] for st in stats) for k in keys}


def _line(name: str, st: dict[str, Any]) -> str:
    return (f"| {name} | {st['old_성공']} → {st['new_성공']} | {st['old_사망']} → {st['new_사망']} | "
            f"{st['old_시간 초과']} → {st['new_시간 초과']} | {st['얻은 성공']} / {st['잃은 성공']} | {st.get('짝 비교', '')} |")


HEAD = "| 비교 | 성공 | 사망 | 시간 초과 | 얻은 / 잃은 성공 | 성공 짝 비교 |\n|---|---|---|---|---|---|"


def _boot(new_by: dict[int, dict], old_by: dict[int, dict], scope=None) -> list[float]:
    keys = sorted(new_by[SEEDS[0]])
    if scope:
        keys = [k for k in keys if k[0] == scope]
    diffs = {k: float(np.mean([float(new_by[s][k]["outcome"] == "SUCCESS") - float(old_by[s][k]["outcome"] == "SUCCESS")
                               for s in SEEDS])) for k in keys}
    return list(map_bootstrap(diffs))


def cmd_summary() -> None:
    val = read_rows(OUT / "val_checkpoints.csv")
    b40_rows = read_rows(VAL_B40)
    greedy_val = _by(read_rows(VAL_GREEDY), "greedy")
    lines = ["# Step 5 B 300만 판단 이어 학습 (11/27)", ""]
    verdict: dict[str, Any] = {}

    # 주 판정: 300만 마지막 대 40만 B (혼합 검증 판)
    per_seed, new_by, old_by = {}, {}, {}
    lines += ["## 주 판정: 300만 마지막 저장본 대 40만 B (혼합 검증 판 300판, 결정적)", HEAD]
    for s in SEEDS:
        new = _by(val, f"ppo@B3m_s{s}_final_det")
        old = _by(b40_rows, f"ppo@B_s{s}_det")
        if not new:
            continue
        st = pair(new, old)
        per_seed[s], new_by[s], old_by[s] = st, new, old
        lines.append(_line(f"시드 {s}: 40만 → 300만", st))
    if len(per_seed) == len(SEEDS):
        total = _sum(list(per_seed.values()))
        lines.append(_line("세 시드 합", total))
        d, lo, hi = _boot(new_by, old_by)
        lines.append(f"\n지도별 재표집 (세 시드 묶음, 10,000번) 성공 차이 300만 − 40만: {d:+.1%} [{lo:+.1%}, {hi:+.1%}]")
        verdict.update(judge(per_seed, total))
        verdict["시드별"] = per_seed
        verdict["세 시드 합"] = total
        lines.append(f"\n**판정 (PROGRESS.md 11/27 규칙): {verdict['판정']}** (시드별 만족 {verdict['시드별 만족']})")
        lines += ["", "시나리오별 (세 시드 합, 판정에 안 씀):", HEAD]
        for sc in SCENARIOS:
            sts = [pair({k: v for k, v in new_by[s].items() if k[0] == sc}, {k: v for k, v in old_by[s].items() if k[0] == sc}) for s in SEEDS]
            lines.append(_line(NAMES[sc], _sum(sts)))
        lines += ["", "Greedy와 (혼합 검증 판, 판정에 안 씀):", HEAD]
        for s in SEEDS:
            lines.append(_line(f"시드 {s}: Greedy → 40만", pair(old_by[s], greedy_val)))
            lines.append(_line(f"시드 {s}: Greedy → 300만", pair(new_by[s], greedy_val)))
        greedy_by = {s: greedy_val for s in SEEDS}
        for name, arm in (("40만", old_by), ("300만", new_by)):
            tot = _sum([pair(arm[s], greedy_val) for s in SEEDS])
            d, lo, hi = _boot(arm, greedy_by)
            verdict[f"검증 판 Greedy → {name}"] = {**tot, "지도별 재표집": [d, lo, hi]}
            lines.append(_line(f"세 시드 합: Greedy → {name}", tot) + f" 지도별 재표집 {d:+.1%} [{lo:+.1%}, {hi:+.1%}]")
        lines.append("맴돌기 판단 비율 40만 → 300만: " + "; ".join(f"시드 {s} {per_seed[s]['loop_old']:.1%} → {per_seed[s]['loop_new']:.1%}" for s in SEEDS))

    # 학습 곡선과 검증 최고 (같은 판으로 고르고 잰 값이라 판정에 쓰지 않음)
    lines += ["", "## 학습 곡선 (혼합 검증 판 성공, 같은 판으로 고르므로 최고 값은 부풀려져 있다)"]
    for s in SEEDS:
        mine = [r for r in val if r["seed_run"] == str(s)]
        if not mine:
            continue
        by = Counter((int(r["steps"]), r["outcome"] == "SUCCESS") for r in mine)
        steps = sorted({int(r["steps"]) for r in mine})
        curve = [(x, by[(x, True)]) for x in steps]
        marks = [f"{x // 10000}만 {n}" for x, n in curve[:-1] if x % 500000 < 50000] + [f"마지막({steps[-1]:,}) {curve[-1][1]}"]
        best_path = run_dir(s) / "best.json"
        best = json.loads(best_path.read_text(encoding="utf-8")) if best_path.exists() else None
        lines.append(f"- 시드 {s}: " + ", ".join(marks) + (f" | 검증 최고 {best['point']} ({best['steps']} 판단) 성공 {best['성공']}" if best else ""))
        # 50만 판단 구간마다 저장본 성공의 평균·최소·최대 (흔들림 크기, 판정에 안 씀)
        windows = []
        for lo_w in range(400000, 3000000, 500000):
            got = [n for x, n in curve if lo_w <= x < lo_w + 500000 or (lo_w == 2900000 and x >= lo_w)]
            if got:
                windows.append(f"{lo_w // 10000}만~{(lo_w + 500000) // 10000 if lo_w < 2900000 else '끝'}{'만' if lo_w < 2900000 else ''} 평균 {np.mean(got):.1f} ({min(got)}~{max(got)}, {len(got)}개)")
        lines.append("  - 구간별: " + "; ".join(windows))
        verdict[f"시드 {s} 곡선"] = curve
        if best:
            verdict[f"시드 {s} 검증 최고"] = best

    # 보조: 비교 전용 판
    comp = read_rows(OUT / "compare_episodes.csv")
    if comp:
        lines += ["", "## 보조: 비교 전용 판 (2000100~2000199, 고르는 데 쓰지 않은 판)", HEAD]
        aux: dict[str, Any] = {}
        names = {"Greedy": lambda s: "greedy", "40만": lambda s: f"ppo@B40_s{s}_det",
                 "300만 마지막": lambda s: f"ppo@B3m_s{s}_final_det", "검증 최고": lambda s: f"ppo@B3m_s{s}_best_det"}
        for old_name, new_name in (("40만", "300만 마지막"), ("40만", "검증 최고"), ("300만 마지막", "검증 최고"),
                                   ("Greedy", "40만"), ("Greedy", "300만 마지막"), ("Greedy", "검증 최고")):
            sts, boot_new, boot_old = [], {}, {}
            for s in SEEDS:
                old, new = _by(comp, names[old_name](s)), _by(comp, names[new_name](s))
                if old and new:
                    st = pair(new, old)
                    sts.append(st)
                    boot_new[s], boot_old[s] = new, old
                    lines.append(_line(f"시드 {s}: {old_name} → {new_name}", st))
            if len(sts) == len(SEEDS):
                tot = _sum(sts)
                d, lo, hi = _boot(boot_new, boot_old)
                tot["지도별 재표집"] = [d, lo, hi]
                lines.append(_line(f"세 시드 합: {old_name} → {new_name}", tot) + f" 지도별 재표집 {d:+.1%} [{lo:+.1%}, {hi:+.1%}]")
                aux[f"{old_name} → {new_name}"] = tot
        verdict["보조 비교 전용 판"] = aux
        lines += ["", "비교 전용 판 시나리오별 (세 시드 합, 판정에 안 씀):", HEAD]
        for old_name, new_name in (("40만", "300만 마지막"), ("40만", "검증 최고"), ("Greedy", "300만 마지막"), ("Greedy", "검증 최고")):
            for sc in SCENARIOS:
                sts = []
                for s in SEEDS:
                    old, new = _by(comp, names[old_name](s)), _by(comp, names[new_name](s))
                    if old and new:
                        sts.append(pair({k: v for k, v in new.items() if k[0] == sc}, {k: v for k, v in old.items() if k[0] == sc}))
                if len(sts) == len(SEEDS):
                    lines.append(_line(f"{NAMES[sc]}: {old_name} → {new_name}", _sum(sts)))
    text = "\n".join(lines)
    print(text)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.md").write_text(text + "\n", encoding="utf-8")
    (OUT / "verdict.json").write_text(json.dumps(verdict, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=("curve", "select", "compare", "summary"))
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    if args.cmd == "curve":
        cmd_curve(args.workers)
    elif args.cmd == "select":
        cmd_select()
    elif args.cmd == "compare":
        cmd_compare(args.workers)
    else:
        cmd_summary()


if __name__ == "__main__":
    main()
