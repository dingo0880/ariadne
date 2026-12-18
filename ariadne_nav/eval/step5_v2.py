"""Step 5 요소를 더한 v2 판 최종 평가 (11/29 밤 사용자 결정, CLAUDE.md 13장 "요소를 더한 v2 판").

판정 규칙은 PROGRESS.md 11/29 "v2 판 계획"에 판을 만들기 전에 적었다.
- 판: retreat_v2·radiation_v2(학습 v2), cbrn_v2·urban_v2(시험 v2) × 960000~960199. 결정적.
- 방법: Greedy, ChainSurvival(d1), EscapeCount(v4), 목표까지 안 보는 ChainSurvival(d0),
  PPO v2 시드 0·1·2(300만 B 저장본을 --resume으로 불러 v2 학습 판에서 340만까지, split_V2r_seed*), 참고로 이어 학습 전 300만 PPO 시드 0·1·2.
- PPO 주 비교: PPO v2 − ChainSurvival, 시험 v2 합. 기존 classify.
- H1 주 비교: ChainSurvival(d1) − d0, 네 시나리오 합, 정확 McNemar 양측 p < 0.05.

실행 (PC):
  python -m ariadne_nav.eval.step5_v2 verdicts      # 출발지 판정 캐시 (판을 한 번만 만든다)
  python -m ariadne_nav.eval.step5_v2 eval-rules
  python -m ariadne_nav.eval.step5_v2 eval-ppo [--which v2|base]
  python -m ariadne_nav.eval.step5_v2 summary
결과: outputs/step5_v2/
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any

from scipy.stats import binomtest

from ariadne_nav.config import load_config
from ariadne_nav.eval import step5_diag
from ariadne_nav.eval.runner import make_agent, play
from ariadne_nav.eval.step5_diag import _factory, read_rows, run_pool, write_rows
from ariadne_nav.eval.step5_hybrid_confirm import SEEDS, Track, _fmt, compare
from ariadne_nav.eval.step5_long import kind
from ariadne_nav.eval.step5_recent import loop_flags
from ariadne_nav.hazards.layers import FieldLayer
from ariadne_nav.hazards.model import Damage
from ariadne_nav.rl import board_cache
from ariadne_nav.rl.settings import load_rl_config

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "step5_v2"
RUNS = ROOT / "outputs" / "rl"
CONFIG = "ppo_split_v2"
BOARDS = range(960000, 960200)
TRAIN_V2 = ("retreat_v2", "radiation_v2")
TEST_V2 = ("cbrn_v2", "urban_v2")
ALL = TRAIN_V2 + TEST_V2
RULES = ("greedy", "chain_d1", "escape_v4", "chain_d0")
NAMES = {"retreat_v2": "후퇴/전진 v2", "radiation_v2": "방사능 v2", "cbrn_v2": "화생방 v2", "urban_v2": "시가전 v2"}
BASE_RUN = {0: "split_B_3m_seed0", 1: "split_B_3m_seed1_part2", 2: "split_B_3m_seed2"}


def v2_name(s: int) -> str:
    return f"ppoV2_s{s}"


def base_name(s: int) -> str:
    return f"ppoB3m_s{s}"


def model_of(which: str, s: int) -> Path:
    return RUNS / (f"split_V2r_seed{s}" if which == "v2" else BASE_RUN[s]) / "final.zip"


def _episode(task: tuple) -> dict[str, Any]:
    method, scenario, seed, verdict, overrides = task
    cfg = load_config(scenario, overrides)
    if method in RULES:
        agent, name = Track(make_agent(method, cfg, seed)), method
    else:
        agent, name = Track(step5_diag._AGENT), "ppo"
    dose: dict[str, float] = {}

    def hook(world) -> None:
        for layer in world.layers:
            if isinstance(layer, FieldLayer) and layer.spec.damage is Damage.CUMULATIVE:
                d = float(layer.concentration(world.pos)) * float(layer.spec.damage_per_tick)
                if d > 0.0:
                    dose[layer.spec.name] = dose.get(layer.spec.name, 0.0) + d

    started = time.perf_counter()
    episode, env, _ = play(scenario, name, seed, overrides, on_tick=hook, agent=agent, world_factory=_factory(verdict))
    outcome = episode.outcome.name
    cause = ""
    if outcome in ("DEAD_INSTANT", "DEAD_LETHAL"):
        cause = episode.killer or ""
    elif outcome == "DEAD_HAZARD" and dose:
        cause = max(dose.items(), key=lambda kv: kv[1])[0]
    flags = loop_flags(agent.history)
    return {
        "method": method, "scenario": scenario, "seed": seed, "outcome": outcome, "ticks": episode.ticks,
        "hp": round(episode.hp, 2), "decisions": episode.decisions, "killer": episode.killer or "", "cause": cause,
        "dose": json.dumps({k: round(v, 3) for k, v in dose.items()}),
        "loop_decisions": int(sum(flags)), "loop_share": round(sum(flags) / max(len(flags), 1), 4),
        "seconds": round(time.perf_counter() - started, 2),
    }


def cmd_verdicts(workers: int) -> None:
    root = OUT / "board_cache"
    for scenario in ALL:
        board_cache.build([scenario], BOARDS, workers, root=root)
    if not board_cache.verify(list(ALL), list(BOARDS)[:2], root=root):
        raise SystemExit("재생한 판이 새로 만든 판과 다릅니다. 멈추고 확인합니다")


def boards() -> list[tuple[str, int, Any]]:
    root = OUT / "board_cache"
    base = []
    for scenario in ALL:
        verdicts = board_cache.load(scenario, root)
        missing = [x for x in BOARDS if x not in verdicts]
        if missing:
            raise SystemExit(f"{scenario}: 출발지 판정이 없는 시드 {len(missing)}개. verdicts를 먼저 돌리세요")
        base += [(scenario, x, verdicts[x]) for x in BOARDS if verdicts[x].attempt >= 0]
    return base


def _run(methods: list[tuple[str, Path | None]], workers: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "episodes.csv"
    done = Counter(r["method"] for r in read_rows(path))
    cfg = load_rl_config(CONFIG)
    base = boards()
    for method, model in methods:
        if model is not None and not model.exists():
            print(f"{method}: 저장본이 없어 건너뜀 ({model})", flush=True)
            continue
        if done.get(method, 0) == len(base):
            continue
        if done.get(method, 0):
            raise ValueError(f"{method}: 일부만 기록돼 있습니다. 그 줄을 지우고 다시 돌리세요")
        started = time.perf_counter()
        rows = run_pool([(method, sc, x, v, cfg["overrides"]) for sc, x, v in base], _episode, model, workers)
        for r in rows:
            r.update(model=str(model or ""), boards="960000")
        write_rows(path, rows, append=True)
        c = Counter(kind(r["outcome"]) for r in rows)
        print(f"{method}: 성공 {c['성공']} 사망 {c['사망']} 시간 초과 {c['시간 초과']} ({time.perf_counter() - started:.0f}초)",
              flush=True)


def cmd_eval_rules(workers: int) -> None:
    _run([(m, None) for m in RULES], workers)


def cmd_eval_ppo(which: str, workers: int) -> None:
    name = v2_name if which == "v2" else base_name
    _run([(name(s), model_of(which, s)) for s in SEEDS], workers)


def _rule_vs(rows, scenarios, a: str, b: str) -> dict[str, Any]:
    A = {(r["scenario"], int(r["seed"])): r["outcome"] == "SUCCESS" for r in rows if r["method"] == a and r["scenario"] in scenarios}
    B = {(r["scenario"], int(r["seed"])): r["outcome"] == "SUCCESS" for r in rows if r["method"] == b and r["scenario"] in scenarios}
    keys = sorted(set(A) & set(B))
    only_a = sum(A[k] and not B[k] for k in keys)
    only_b = sum(B[k] and not A[k] for k in keys)
    p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    return {"boards": len(keys), f"{a} 성공": sum(A[k] for k in keys), f"{b} 성공": sum(B[k] for k in keys),
            "한쪽만 성공": [only_a, only_b], "p": p, "판정": "확인" if p < 0.05 and only_a > only_b else "미확인"}


def _rates(rows, method: str, scenarios) -> str:
    mine = [r for r in rows if r["method"] == method and r["scenario"] in scenarios]
    if not mine:
        return "-"
    c = Counter(kind(r["outcome"]) for r in mine)
    n = len(mine)
    return f"{c['성공'] / n:.1%} / {c['사망'] / n:.1%} / {c['시간 초과'] / n:.1%} ({n}판)"


def cmd_summary() -> None:
    rows = read_rows(OUT / "episodes.csv")
    methods = sorted({r["method"] for r in rows})
    lines = ["# Step 5 요소를 더한 v2 판 (11/29~30, 960000~960199, 결정적)", ""]
    lines.append("## 방법별 성공 / 사망 / 시간 초과")
    lines.append("| 방법 | 학습 v2 (후퇴/전진·방사능) | 시험 v2 (화생방·시가전) | " + " | ".join(NAMES[s] for s in ALL) + " |")
    lines.append("|---|---|---|" + "---|" * len(ALL))
    for m in methods:
        lines.append(f"| {m} | {_rates(rows, m, TRAIN_V2)} | {_rates(rows, m, TEST_V2)} | "
                     + " | ".join(_rates(rows, m, (s,)) for s in ALL) + " |")
    verdict: dict[str, Any] = {}
    h1 = _rule_vs(rows, ALL, "chain_d1", "chain_d0")
    verdict["H1 (d1 − d0, 네 시나리오 합)"] = h1
    lines += ["", f"## H1: ChainSurvival(d1) − 목표까지 안 보는 d0 (네 시나리오 합 {h1['boards']}판)",
              f"- 한쪽만 성공한 판 {h1['한쪽만 성공'][0]} : {h1['한쪽만 성공'][1]}, 정확 McNemar p = {h1['p']:.3g}",
              f"- **판정: {h1['판정']}**"]
    for sc in ALL:
        st = _rule_vs(rows, (sc,), "chain_d1", "chain_d0")
        lines.append(f"- {NAMES[sc]}: {st['한쪽만 성공'][0]} : {st['한쪽만 성공'][1]}, p = {st['p']:.3g}")
    have_v2 = all(any(r["method"] == v2_name(s) for r in rows) for s in SEEDS)
    if have_v2:
        for group, scen in (("시험 v2 합 (주 판정)", TEST_V2), ("학습 v2 합", TRAIN_V2)):
            for against, rule in (("ChainSurvival", "chain_d1"), ("Greedy", "greedy")):
                st = compare(rows, scen, v2_name, lambda s, r=rule: r, against)
                verdict[f"PPO v2 − {against}, {group}"] = st
                lines += _fmt(f"PPO v2 − {against}, {group}", st)
        if all(any(r["method"] == base_name(s) for r in rows) for s in SEEDS):
            for group, scen in (("시험 v2 합", TEST_V2), ("학습 v2 합", TRAIN_V2)):
                st = compare(rows, scen, v2_name, base_name, "이어 학습 전 PPO")
                verdict[f"PPO v2 − 이어 학습 전 300만 PPO, {group}"] = st
                lines += _fmt(f"PPO v2 − 이어 학습 전 300만 PPO, {group} (함께 보고)", st)
    else:
        lines.append("\nPPO v2 세 시드가 다 평가되지 않아 PPO 판정은 아직 없다.")
    causes = {m: dict(Counter(r["cause"] for r in rows if r["method"] == m and r["cause"])) for m in methods}
    lines += ["", "## 사망 원인 (함께 보고)"] + [f"- {m}: {json.dumps(c, ensure_ascii=False)}" for m, c in causes.items()]
    text = "\n".join(lines)
    print(text)
    (OUT / "summary.md").write_text(text + "\n", encoding="utf-8")
    (OUT / "verdict.json").write_text(json.dumps(verdict, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=("verdicts", "eval-rules", "eval-ppo", "summary"))
    parser.add_argument("--which", choices=("v2", "base"), default="v2")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    if args.cmd == "verdicts":
        cmd_verdicts(args.workers)
    elif args.cmd == "eval-rules":
        cmd_eval_rules(args.workers)
    elif args.cmd == "eval-ppo":
        cmd_eval_ppo(args.which, args.workers)
    else:
        cmd_summary()


if __name__ == "__main__":
    main()
