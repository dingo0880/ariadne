"""Step 5 섞기 확장: 넘겨받는 쪽을 ChainSurvival d1·EscapeCount v4로 (11/29 사용자 결정). 재학습은 없다.

물음: 가장 센 규칙에 PPO를 얹으면 그 규칙만 쓸 때보다 나은가.
계획과 판정 규칙은 PROGRESS.md 11/29 "섞기 확장 계획"에 판을 열기 전에 적었다.

- 넘기는 규칙은 기존 섞기 그대로다 (`step5_hybrid.Hybrid`, 주 변형 `or`: 맴돌기 판단 8번째 또는 남은 틱 ≤ 1.5 × 목표까지 지형 시간).
  넘겨받는 쪽만 Greedy, d1, v4 중 하나다. 세 규칙 모두 판단 사이에 기억이 없다.
- 모델: 300만 B 시드 0·1·2의 마지막 저장본, 결정적.
- 판: 시나리오마다 920000~920199 (`seeds.HYBRID_EXT_SEEDS`). 출발지 판정을 한 번 기록해 모든 방법이 재생한다.
- 주 비교 두 개 (둘 다 보고): 섞기(d1) − d1, 섞기(v4) − v4. 주 판정 묶음은 학습 시나리오 합이다.

실행 (PC):
  python -m ariadne_nav.eval.step5_hybrid_ext verdicts
  python -m ariadne_nav.eval.step5_hybrid_ext eval --group train
  python -m ariadne_nav.eval.step5_hybrid_ext eval --group test
  python -m ariadne_nav.eval.step5_hybrid_ext summary
  --smoke: 개발 시드 몇 개로 코드만 점검한다 (outputs/step5_hybrid_ext_smoke/).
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
from ariadne_nav.eval.runner import make_agent, play
from ariadne_nav.eval.seeds import HYBRID_EXT_SEEDS
from ariadne_nav.eval.step5_diag import _factory, read_rows, run_pool, write_rows
from ariadne_nav.eval.step5_hybrid import LOOP_COUNT, TIME_MARGIN, Hybrid
from ariadne_nav.eval.step5_hybrid_confirm import (GROUPS, NAMES, SEEDS, TEST, TRAIN, Track, _by, _fmt, compare,
                                                   ppo_name, single)
from ariadne_nav.eval.step5_long import final_path, kind
from ariadne_nav.eval.step5_recent import loop_flags
from ariadne_nav.hazards.layers import FieldLayer
from ariadne_nav.hazards.model import Damage
from ariadne_nav.rl import board_cache
from ariadne_nav.rl.settings import load_rl_config

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "step5_hybrid_ext"
SMOKE_OUT = ROOT / "outputs" / "step5_hybrid_ext_smoke"
CONFIG = "ppo_path_risk"
SMOKE_SEEDS = range(0, 3)
RULE = "or"  # 넘기는 규칙 (기존 섞기의 주 변형)
FALLBACKS = {"greedy": "Greedy", "chain_d1": "ChainSurvival d1", "escape_v4": "EscapeCount v4"}
SHORT = {"greedy": "greedy", "chain_d1": "d1", "escape_v4": "v4"}


def hyb_name(s: int, fallback: str) -> str:
    return f"hyb@B3m_s{s}_{RULE}_{SHORT[fallback]}"


def methods() -> list[tuple[str, Path | None, str | None]]:
    """(이름, 저장본, 넘겨받는 규칙). 시드마다 순수 PPO를 먼저 돌려야 섞기의 재현 확인을 할 수 있다."""
    out: list[tuple[str, Path | None, str | None]] = [(m, None, None) for m in FALLBACKS]
    for s in SEEDS:
        out.append((ppo_name(s), final_path(s), None))
        out += [(hyb_name(s, f), final_path(s), f) for f in FALLBACKS]
    return out


def _episode(task: tuple) -> dict[str, Any]:
    method, scenario, seed, verdict, overrides, fallback = task
    cfg = load_config(scenario, overrides)
    if method in FALLBACKS:
        agent, name = Track(make_agent(method, cfg, seed)), method
    elif fallback is None:
        agent, name = Track(step5_diag._AGENT), "ppo"
    else:
        agent, name = Hybrid(step5_diag._AGENT, make_agent(fallback, cfg, seed), RULE), "ppo"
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
    sw = agent.switched
    return {
        "method": method, "fallback": fallback or "", "scenario": scenario, "seed": seed, "outcome": outcome,
        "ticks": episode.ticks, "hp": round(episode.hp, 2), "decisions": episode.decisions, "killer": episode.killer or "",
        "cause": cause, "dose": json.dumps({k: round(v, 3) for k, v in dose.items()}),
        "loop_decisions": int(sum(flags)), "loop_share": round(sum(flags) / max(len(flags), 1), 4),
        "switched": sw is not None, "switch_reason": sw[2] if sw else "",
        "switch_decision": sw[0] if sw else "", "switch_frac": round(sw[1] / env.world.max_ticks, 3) if sw else "",
        "seconds": round(time.perf_counter() - started, 2),
    }


# 판 ----------------------------------------------------------------------------------------


def _out(smoke: bool) -> Path:
    return SMOKE_OUT if smoke else OUT


def _seeds(smoke: bool) -> list[int]:
    return list(SMOKE_SEEDS) if smoke else list(HYBRID_EXT_SEEDS)


def cmd_verdicts(workers: int, smoke: bool) -> None:
    root = _out(smoke) / "board_cache"
    for scenario in TRAIN + TEST:
        board_cache.build([scenario], _seeds(smoke), workers, root=root)
    if not board_cache.verify(list(TRAIN + TEST), _seeds(smoke)[:3], root=root):
        raise SystemExit("재생한 판이 새로 만든 판과 다릅니다. 멈추고 확인합니다")


def group_boards(group: str, smoke: bool) -> tuple[list[tuple[str, int, Any]], dict[str, int]]:
    root = _out(smoke) / "board_cache"
    base, skipped = [], {}
    for scenario in GROUPS[group]:
        verdicts = board_cache.load(scenario, root)
        seeds = _seeds(smoke)
        missing = [x for x in seeds if x not in verdicts]
        if missing:
            raise SystemExit(f"{scenario}: 출발지 판정이 없는 시드 {len(missing)}개. verdicts를 먼저 돌리세요")
        usable = [x for x in seeds if verdicts[x].attempt >= 0]
        skipped[scenario] = len(seeds) - len(usable)
        base += [(scenario, x, verdicts[x]) for x in usable]
    return base, skipped


# 평가 ----------------------------------------------------------------------------------------


def cmd_eval(group: str, workers: int, smoke: bool) -> None:
    out = _out(smoke)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{group}_episodes.csv"
    done = Counter(r["method"] for r in read_rows(path))
    cfg = load_rl_config(CONFIG)
    base, skipped = group_boards(group, smoke)
    if any(skipped.values()):
        print(f"판을 만들 수 없어 뺀 시드: {skipped}", flush=True)
    for method, model, fallback in methods():
        if model is not None and not model.exists():
            raise SystemExit(f"{method}: 저장본이 없습니다 ({model})")
        if done.get(method, 0) == len(base):
            continue
        if done.get(method, 0):
            raise ValueError(f"{method}: 일부만 기록돼 있습니다. 그 줄을 지우고 다시 돌리세요")
        started = time.perf_counter()
        rows = run_pool([(method, sc, x, v, cfg["overrides"], fallback) for sc, x, v in base], _episode, model, workers)
        bad = 0
        if fallback is not None:
            s = int(method.split("_s")[1].split("_")[0])
            pure = {(r["scenario"], int(r["seed"])): (r["outcome"], int(r["ticks"]))
                    for r in read_rows(path) if r["method"] == ppo_name(s)}
            bad = sum(pure[(r["scenario"], r["seed"])] != (r["outcome"], r["ticks"]) for r in rows if not r["switched"])
        for r in rows:
            r.update(model=str(model or ""), group=group, boards="smoke" if smoke else "920000")
        write_rows(path, rows, append=True)
        c = Counter(kind(r["outcome"]) for r in rows)
        extra = f", 넘긴 판 {sum(r['switched'] for r in rows)}, 넘기지 않은 판 중 순수 PPO와 다른 판 {bad}" if fallback else ""
        print(f"[{group}] {method}: 성공 {c['성공']} 사망 {c['사망']} 시간 초과 {c['시간 초과']}{extra}"
              f" ({time.perf_counter() - started:.0f}초)", flush=True)
        if bad:
            raise SystemExit(f"{method}: 넘기지 않은 판이 순수 PPO와 {bad}판 다릅니다. 멈추고 확인합니다")


# 요약 ----------------------------------------------------------------------------------------


def _switches(rows: list[dict[str, str]], scenarios: tuple[str, ...], fallback: str) -> dict[str, Any]:
    mine = [r for r in rows if r["fallback"] == fallback and r["scenario"] in scenarios and r["method"].startswith("hyb@")]
    sw = [r for r in mine if r["switched"] == "True"]
    trans: dict[str, int] = {}
    for s in SEEDS:
        pure = _by(rows, ppo_name(s), scenarios)
        for r in (x for x in sw if x["method"] == hyb_name(s, fallback)):
            key = f"{kind(pure[(r['scenario'], int(r['seed']))]['outcome'])} → {kind(r['outcome'])}"
            trans[key] = trans.get(key, 0) + 1
    return {"판": len(mine), "넘긴 판": len(sw), "이유": dict(Counter(r["switch_reason"] for r in sw)),
            "넘긴 시점 중앙값": float(np.median([float(r["switch_frac"]) for r in sw])) if sw else None,
            "순수 PPO 끝 → 넘긴 뒤 끝": dict(sorted(trans.items()))}


def cmd_summary(smoke: bool) -> None:
    out = _out(smoke)
    lines = [f"# Step 5 섞기 확장: 넘겨받는 쪽을 d1·v4로 (11/29, 920000~920199, 결정적){' (코드 점검, 결과 아님)' if smoke else ''}", "",
             f"넘기는 규칙은 기존 섞기 그대로다: 맴돌기 판단 {LOOP_COUNT}번째 또는 남은 틱 ≤ {TIME_MARGIN} × 목표까지 지형 시간.",
             "판정 규칙은 PROGRESS.md 11/29 \"섞기 확장 계획\"에 판을 열기 전에 적었다.",
             "주 비교는 섞기(d1) − d1, 섞기(v4) − v4 두 개이고 둘 다 보고한다."]
    verdict: dict[str, Any] = {"loop_count": LOOP_COUNT, "time_margin": TIME_MARGIN}
    for group, scenarios in GROUPS.items():
        rows = read_rows(out / f"{group}_episodes.csv")
        have = Counter(r["method"] for r in rows)
        if not rows or len({have.get(m, 0) for m, _, _ in methods()}) != 1:
            lines.append(f"\n## {'학습' if group == 'train' else '시험'} 시나리오: 아직 다 돌지 않았다 ({dict(have)})")
            continue
        title = "주 판정: 학습 시나리오 합" if group == "train" else "처음 보는 시나리오 합 (채택에 안 씀)"
        entry: dict[str, Any] = {}
        for f in ("chain_d1", "escape_v4"):
            entry[f"섞기({SHORT[f]}) 대 {FALLBACKS[f]}"] = compare(rows, scenarios, lambda s, f=f: hyb_name(s, f),
                                                                 lambda s, f=f: f, FALLBACKS[f])
        entry["판정"] = {k: v["분류"] for k, v in entry.items()}
        lines.append(f"\n## {title}")
        for k, v in entry["판정"].items():
            lines.append(f"- **{k}: {v}**")
        lines.append("- 주 비교가 둘이라, 하나만 통과했다면 우연일 수 있다.")
        for f in ("chain_d1", "escape_v4"):
            lines += _fmt(f"섞기({SHORT[f]}) 대 {FALLBACKS[f]} 혼자 [판정]", entry[f"섞기({SHORT[f]}) 대 {FALLBACKS[f]}"])
        g = lambda s: "greedy"  # noqa: E731
        lines.append("\n### 함께 보고 (판정에 안 씀)")
        for f in FALLBACKS:
            key = f"섞기({SHORT[f]}) 대 Greedy"
            entry[key] = compare(rows, scenarios, lambda s, f=f: hyb_name(s, f), g)
            lines += _fmt(key + (" (세 번째 판 범위의 재현)" if f == "greedy" else ""), entry[key])
        for f in FALLBACKS:
            key = f"순수 PPO 대 {FALLBACKS[f]}"
            entry[key] = compare(rows, scenarios, ppo_name, lambda s, f=f: f, FALLBACKS[f])
            lines += _fmt(key, entry[key])
        for f in ("chain_d1", "escape_v4"):
            st = single(rows, scenarios, f, "greedy")
            entry[f"{FALLBACKS[f]} 대 Greedy"] = st
            lines.append(f"- {FALLBACKS[f]} 대 Greedy: 성공 {st['old_성공']} → {st['new_성공']}, 사망 {st['old_사망']} → {st['new_사망']}, "
                         f"시간 초과 {st['old_시간 초과']} → {st['new_시간 초과']}, 얻은 / 잃은 {st['얻은 성공']} / {st['잃은 성공']}, {st['짝 비교']}")
        lines.append("\n### 시나리오별 (판정에 안 씀)")
        entry["시나리오별"] = {}
        for sc in scenarios:
            st = {}
            for f in FALLBACKS:
                st[f"섞기({SHORT[f]}) 대 {FALLBACKS[f]}"] = compare(rows, (sc,), lambda s, f=f: hyb_name(s, f), lambda s, f=f: f, FALLBACKS[f])
            entry["시나리오별"][NAMES[sc]] = st
            for k, v in st.items():
                lines += _fmt(f"{NAMES[sc]}: {k}", v)
        for f in FALLBACKS:
            sw = _switches(rows, scenarios, f)
            entry[f"넘긴 판 ({SHORT[f]})"] = sw
            lines.append(f"\n넘긴 판 ({FALLBACKS[f]}): {sw['넘긴 판']}/{sw['판']}, 이유 {sw['이유']}, "
                         f"넘긴 시점 중앙값 {sw['넘긴 시점 중앙값']}, 순수 PPO 끝 → 넘긴 뒤 끝 {sw['순수 PPO 끝 → 넘긴 뒤 끝']}")
        verdict[group] = entry
    text = "\n".join(lines)
    print(text)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.md").write_text(text + "\n", encoding="utf-8")
    (out / "verdict.json").write_text(json.dumps(verdict, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=("verdicts", "eval", "summary"))
    parser.add_argument("--group", choices=tuple(GROUPS), default="train")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.cmd == "verdicts":
        cmd_verdicts(args.workers, args.smoke)
    elif args.cmd == "eval":
        cmd_eval(args.group, args.workers, args.smoke)
    else:
        cmd_summary(args.smoke)


if __name__ == "__main__":
    main()
