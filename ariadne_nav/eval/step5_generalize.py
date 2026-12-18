"""Step 5 일반화 시험 (11/27 사용자 확정). B가 처음 보는 위험 조합에서 같은 판의 Greedy와 비교해 어떤 성적을 내는가.

결과 이름은 "학습하지 않은 시나리오·조합에 대한 일반화"다. "영역 간 전이"라고 부르지 않는다.
계획과 판정 규칙은 PROGRESS.md 11/27 "일반화 시험 계획"에 시험 판을 열기 전에 적었다.

- 모델: B 시드 0·1·2의 final.zip (403,200 판단), 결정적, ppo_path_risk 관측 설정. Greedy는 같은 판을 다시 돌린다.
- 판: 시험 시나리오(화생방·시가전·건물 화재)와 학습 시나리오(후퇴/전진·방사능·CQB, 기준선)의 900000~900199.
  출발지 판정은 판마다 한 번만 하고 기록해서(outputs/step5_generalize/board_cache) 모든 방법이 재생한다.
- 조합: 성질 5축 + 위협이 보는 높이. 학습 시나리오 위험에 있던 조합이면 "본 조합".
- 사망 분해: 즉사·확률적 치명은 엔진이 기록한 위험, 누적 피해 사망은 가장 많이 받은 위험.
- 판정 (세 시험 시나리오 합): B − Greedy 성공 차이의 판 단위 재표집 95% 구간(세 시드 묶음)
  하한 > 0이고 사망 차이 ≤ 0 → "B가 Greedy보다 낫다", 상한 < 0 → "B가 Greedy보다 못하다", 그 밖 → "구분되지 않는다".

실행 (PC):
  python -m ariadne_nav.eval.step5_generalize verdicts          # 출발지 판정 기록 (방법은 돌리지 않는다)
  python -m ariadne_nav.eval.step5_generalize eval
  python -m ariadne_nav.eval.step5_generalize summary
  --smoke: 시험 판이 아닌 개발 시드(0번대) 몇 개로 코드만 점검한다. 결과는 outputs/step5_generalize_smoke/에 쓰고 쓰지 않는다.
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

from ariadne_nav.config import load_config
from ariadne_nav.eval import step5_diag
from ariadne_nav.eval.report import Paired, read_results
from ariadne_nav.eval.runner import make_agent, play
from ariadne_nav.eval.seeds import eval_seeds
from ariadne_nav.eval.step5_diag import read_rows, run_pool, write_rows
from ariadne_nav.eval.step5_hp_change import map_bootstrap
from ariadne_nav.hazards.layers import FieldLayer
from ariadne_nav.hazards.model import Damage, HazardSpec
from ariadne_nav.rl import board_cache
from ariadne_nav.rl.settings import load_rl_config

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "step5_generalize"
SMOKE_OUT = ROOT / "outputs" / "step5_generalize_smoke"
RUNS = ROOT / "outputs" / "rl"
CONFIG = "ppo_path_risk"
SEEDS = (0, 1, 2)
TRAIN = ("retreat", "radiation", "cqb")
TEST = ("cbrn", "urban", "fire")
NAMES = {"retreat": "후퇴/전진", "radiation": "방사능", "cqb": "CQB", "cbrn": "화생방", "urban": "시가전", "fire": "건물 화재"}
STEP4 = {
    "retreat": "2026-11-05_step4_retreat_results.csv",
    "cbrn": "2026-11-06_step4_cbrn_results.csv",
    "urban": "2026-11-07_step4_urban_results.csv",
    "radiation": "2026-11-07_step4_radiation_results.csv",
    "cqb": "2026-11-07_step4_cqb_results.csv",
    "fire": "2026-11-07_step4_fire_results.csv",
}
VALIDATION_GAP = (389 - 447) / 900  # 검증 판 B − Greedy (11/25 기록, 세 시드 합)
SMOKE_SEEDS = range(0, 3)


def methods() -> list[dict[str, Any]]:
    out = [{"method": "greedy", "model": None}]
    out += [{"method": f"ppo@B_s{s}_det", "model": RUNS / f"split_B_separate_seed{s}" / "final.zip"} for s in SEEDS]
    return out


# 조합 ------------------------------------------------------------------------------------


def combo(spec: HazardSpec) -> tuple[str, ...]:
    """성질 5축 + 위협이 보는 높이 (11/27 사용자 확정)."""
    return (spec.visibility.name, spec.shape.name, spec.dynamics.name, spec.damage.name, spec.onset.name,
            str(spec.properties()["고도 차이"]["viewer"]))


def hazard_specs(scenario: str) -> dict[str, HazardSpec]:
    return {raw["name"]: HazardSpec.from_config(raw) for raw in load_config(scenario).get("hazards") or []}


def seen_combos() -> set[tuple[str, ...]]:
    return {combo(spec) for s in TRAIN for spec in hazard_specs(s).values()}


def unseen_names(scenario: str, seen: set[tuple[str, ...]]) -> set[str]:
    return {name for name, spec in hazard_specs(scenario).items() if combo(spec) not in seen}


# 출발지 판정 ------------------------------------------------------------------------------


def _paths(smoke: bool) -> tuple[Path, range | None]:
    return (SMOKE_OUT if smoke else OUT), (SMOKE_SEEDS if smoke else None)


def _seeds(scenario: str, smoke: bool) -> list[int]:
    return list(SMOKE_SEEDS) if smoke else list(eval_seeds(load_config(scenario)))


def cmd_verdicts(workers: int, smoke: bool) -> None:
    out, _ = _paths(smoke)
    root = out / "board_cache"
    for scenario in TRAIN + TEST:
        board_cache.build([scenario], _seeds(scenario, smoke), workers, root=root)
    # 재생한 판과 새로 만든 판이 같은지 일부 확인한다 (시나리오마다 앞의 3판)
    ok = board_cache.verify(list(TRAIN + TEST), _seeds("cbrn", smoke)[:3], root=root)
    if not ok:
        raise SystemExit("재생한 판이 새로 만든 판과 다릅니다. 멈추고 확인합니다")


# 평가 ------------------------------------------------------------------------------------


def _episode(task: tuple) -> dict[str, Any]:
    method, scenario, seed, verdict, overrides = task
    agent = step5_diag._AGENT if method.startswith("ppo") else make_agent(method, load_config(scenario, overrides), seed)
    dose: dict[str, float] = {}

    def hook(world) -> None:
        for layer in world.layers:
            if isinstance(layer, FieldLayer) and layer.spec.damage is Damage.CUMULATIVE:
                d = float(layer.concentration(world.pos)) * float(layer.spec.damage_per_tick)
                if d > 0.0:
                    dose[layer.spec.name] = dose.get(layer.spec.name, 0.0) + d

    factory = lambda cfg, s, hidden_seed=None: board_cache.ReplayWorld(cfg, s, verdict, hidden_seed)  # noqa: E731
    started = time.perf_counter()
    episode, env, _ = play(scenario, "ppo" if method.startswith("ppo") else method, seed, overrides,
                           on_tick=hook, agent=agent, world_factory=factory)
    outcome = episode.outcome.name
    cause = ""
    if outcome in ("DEAD_INSTANT", "DEAD_LETHAL"):
        cause = episode.killer or ""
    elif outcome == "DEAD_HAZARD" and dose:
        cause = max(dose.items(), key=lambda kv: kv[1])[0]
    return {
        "method": method, "scenario": scenario, "seed": seed, "outcome": outcome, "ticks": episode.ticks,
        "hp": round(episode.hp, 3), "decisions": episode.decisions, "killer": episode.killer or "", "cause": cause,
        "dose": json.dumps({k: round(v, 3) for k, v in dose.items()}), "seconds": round(time.perf_counter() - started, 2),
    }


def cmd_eval(workers: int, smoke: bool) -> None:
    out, _ = _paths(smoke)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "episodes.csv"
    done = Counter(r["method"] for r in read_rows(path))
    cfg = load_rl_config(CONFIG)
    verdicts = {s: board_cache.load(s, out / "board_cache") for s in TRAIN + TEST}
    base = []
    skipped = {}
    for scenario in TRAIN + TEST:
        seeds = _seeds(scenario, smoke)
        usable = [x for x in seeds if verdicts[scenario][x].attempt >= 0]
        skipped[scenario] = len(seeds) - len(usable)
        base += [(scenario, x, verdicts[scenario][x]) for x in usable]
    if any(skipped.values()):
        print(f"판을 만들 수 없어 뺀 시드: {skipped}")
    for m in methods():
        if m["model"] is not None and not m["model"].exists():
            raise SystemExit(f"{m['method']}: 저장본이 없습니다 ({m['model']})")
        if done.get(m["method"], 0) == len(base):
            continue
        if done.get(m["method"], 0):
            raise ValueError(f"{m['method']}: 일부만 기록돼 있습니다. 그 줄을 지우고 다시 돌리세요")
        started = time.perf_counter()
        rows = run_pool([(m["method"], s, x, v, cfg["overrides"]) for s, x, v in base], _episode, m["model"], workers)
        write_rows(path, rows, append=True)
        print(f"{m['method']}: {len(rows)}판, {time.perf_counter() - started:.0f}초", flush=True)
    cmd_summary(smoke)


# 요약 ------------------------------------------------------------------------------------


def classify(diff: float, lo: float, hi: float, death_diff: float) -> str:
    if lo > 0 and death_diff <= 0:
        return "B가 Greedy보다 낫다"
    if hi < 0:
        return "B가 Greedy보다 못하다"
    return "구분되지 않는다"


def _group(rows: list[dict[str, str]], scenarios: tuple[str, ...], seen: set) -> dict[str, Any]:
    """시나리오 묶음 하나: B(세 시드)와 Greedy를 판마다 짝지은 수치와 재표집 구간."""
    g = {(r["scenario"], r["seed"]): r for r in rows if r["method"] == "greedy" and r["scenario"] in scenarios}
    bs = {s: {(r["scenario"], r["seed"]): r for r in rows if r["method"] == f"ppo@B_s{s}_det" and r["scenario"] in scenarios}
          for s in SEEDS}
    keys = sorted(g)
    if not keys or any(set(b) != set(g) for b in bs.values()):
        raise ValueError(f"{scenarios}: 방법마다 판이 다릅니다")
    succ = lambda r: float(r["outcome"] == "SUCCESS")  # noqa: E731
    dead = lambda r: float(r["outcome"].startswith("DEAD"))  # noqa: E731
    timeout = lambda r: float(r["outcome"] == "TIMEOUT")  # noqa: E731
    d_succ = {k: float(np.mean([succ(bs[s][k]) for s in SEEDS])) - succ(g[k]) for k in keys}
    d_dead = {k: float(np.mean([dead(bs[s][k]) for s in SEEDS])) - dead(g[k]) for k in keys}
    out: dict[str, Any] = {"boards": len(keys)}
    out["success_diff"] = list(map_bootstrap(d_succ))
    out["death_diff"] = list(map_bootstrap(d_dead))
    out["판정"] = classify(*out["success_diff"], out["death_diff"][0])
    out["Greedy"] = {"성공": int(sum(succ(g[k]) for k in keys)), "사망": int(sum(dead(g[k]) for k in keys)),
                     "시간 초과": int(sum(timeout(g[k]) for k in keys))}
    for s in SEEDS:
        b = bs[s]
        p = Paired(int(sum(succ(b[k]) and not succ(g[k]) for k in keys)), int(sum(succ(g[k]) and not succ(b[k]) for k in keys)), len(keys))
        lo, hi = p.interval
        out[f"B 시드 {s}"] = {"성공": int(sum(succ(b[k]) for k in keys)), "사망": int(sum(dead(b[k]) for k in keys)),
                            "시간 초과": int(sum(timeout(b[k]) for k in keys)),
                            "성공 짝 비교": f"{p.difference:+.1%} [{lo:+.1%}, {hi:+.1%}] p={p.p_value:.3f}"}
    # 사망 분해: 죽인 위험의 조합이 본 것인지 처음 본 것인지 (B는 세 시드 평균)
    def split(rs: list[dict[str, str]]) -> dict[str, int]:
        c = Counter()
        for r in rs:
            if not r["outcome"].startswith("DEAD"):
                continue
            spec = hazard_specs(r["scenario"]).get(r["cause"])
            c["처음 본 조합" if spec is not None and combo(spec) not in seen else ("본 조합" if spec is not None else "알 수 없음")] += 1
        return dict(c)
    out["사망 분해 Greedy"] = split([g[k] for k in keys])
    out["사망 분해 B (세 시드 합)"] = split([bs[s][k] for s in SEEDS for k in keys])
    causes_g = Counter(g[k]["cause"] for k in keys if g[k]["outcome"].startswith("DEAD"))
    causes_b = Counter(bs[s][k]["cause"] for s in SEEDS for k in keys if bs[s][k]["outcome"].startswith("DEAD"))
    out["죽인 위험 Greedy"] = dict(causes_g.most_common())
    out["죽인 위험 B (세 시드 합)"] = dict(causes_b.most_common())
    return out


def _step4_check(rows: list[dict[str, str]]) -> dict[str, str]:
    out = {}
    for scenario in TRAIN + TEST:
        old = {e.seed: (e.outcome.name, e.ticks) for e in read_results(ROOT / "docs" / "results" / STEP4[scenario]) if e.method == "greedy"}
        new = {int(r["seed"]): (r["outcome"], int(r["ticks"])) for r in rows if r["method"] == "greedy" and r["scenario"] == scenario}
        common = [s for s in new if s in old]
        same = sum(new[s] == old[s] for s in common)
        out[scenario] = f"{same}/{len(common)}"
    return out


def _fmt(name: str, st: dict[str, Any]) -> list[str]:
    d, lo, hi = st["success_diff"]
    dd, dlo, dhi = st["death_diff"]
    lines = [f"\n### {name} ({st['boards']}판)",
             f"- 성공 차이 B − Greedy (판 단위 재표집, 세 시드 묶음): {d:+.1%} [{lo:+.1%}, {hi:+.1%}]",
             f"- 사망 차이 B − Greedy: {dd:+.1%} [{dlo:+.1%}, {dhi:+.1%}]",
             f"- 분류: **{st['판정']}**",
             f"- Greedy 성공/사망/시간 초과: {st['Greedy']['성공']}/{st['Greedy']['사망']}/{st['Greedy']['시간 초과']}"]
    for s in SEEDS:
        b = st[f"B 시드 {s}"]
        lines.append(f"- B 시드 {s} 성공/사망/시간 초과: {b['성공']}/{b['사망']}/{b['시간 초과']}, 성공 짝 비교 {b['성공 짝 비교']}")
    lines.append(f"- 사망 분해 (죽인 위험의 조합): Greedy {st['사망 분해 Greedy']}, B 세 시드 합 {st['사망 분해 B (세 시드 합)']}")
    lines.append(f"- 죽인 위험: Greedy {st['죽인 위험 Greedy']}, B 세 시드 합 {st['죽인 위험 B (세 시드 합)']}")
    return lines


def cmd_summary(smoke: bool = False) -> None:
    out, _ = _paths(smoke)
    rows = read_rows(out / "episodes.csv")
    for r in rows:
        r["seed"] = int(r["seed"])
    seen = seen_combos()
    lines = ["# Step 5 일반화 시험: 학습하지 않은 시나리오·조합에서 B와 Greedy" + (" (코드 점검, 결과 아님)" if smoke else ""),
             "", "처음 본 조합 (성질 5축 + 위협이 보는 높이): "
             + ", ".join(f"{NAMES[s]} {sorted(unseen_names(s, seen))}" for s in TEST)]
    if not smoke:
        lines.append(f"Greedy가 Step 4 기록과 끝·틱이 같은 판: {_step4_check(rows)}")
    verdict: dict[str, Any] = {}
    test = _group(rows, TEST, seen)
    verdict["시험 시나리오 합"] = test
    verdict["판정"] = test["판정"]
    lines += ["\n## 주 판정: 세 시험 시나리오 합", *_fmt("시험 시나리오 합", test)]
    base = _group(rows, TRAIN, seen)
    verdict["학습 시나리오 시험 판 합 (기준선)"] = base
    lines += ["\n## 기준선: 학습 시나리오의 시험 판 합 (본 조합, 새 지도)", *_fmt("학습 시나리오 합", base),
              f"- 검증 판의 B − Greedy (11/25 기록, 세 시드 합): {VALIDATION_GAP:+.1%}"]
    lines.append("\n## 시나리오별 (판정에 안 씀)")
    for s in TEST + TRAIN:
        st = _group(rows, (s,), seen)
        verdict[NAMES[s]] = st
        lines += _fmt(f"{NAMES[s]} ({'시험' if s in TEST else '학습'} 시나리오)", st)
    lines.append(f"\n## 판정 (PROGRESS.md 11/27 규칙, 세 시험 시나리오 합): {verdict['판정']}")
    text = "\n".join(lines)
    print(text)
    (out / "summary.md").write_text(text + "\n", encoding="utf-8")
    (out / "verdict.json").write_text(json.dumps(verdict, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=("verdicts", "eval", "summary"))
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.cmd == "verdicts":
        cmd_verdicts(args.workers, args.smoke)
    elif args.cmd == "eval":
        cmd_eval(args.workers, args.smoke)
    else:
        cmd_summary(args.smoke)


if __name__ == "__main__":
    main()
