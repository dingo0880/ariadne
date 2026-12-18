"""Step 5 섞기 새 판 확인 (11/29 사용자 결정). 재학습은 없다.

검증 판(2000000~2000099)에서 본 "학습 없이 섞기"(`step5_hybrid`)의 이득이 새 판에서도 나오는지 본다.
섞기 규칙은 검증 판 결과를 본 뒤 만들었으므로, 결과를 본 뒤 만든 규칙을 재는 새 범위 910000~910199에서 잰다.
계획과 판정 규칙은 PROGRESS.md 11/29 "섞기 새 판 확인 계획"에 판을 열기 전에 적었다.

- 모델: 300만 B 시드 0·1·2의 마지막 저장본 (`step5_long.final_path`), 결정적, ppo_path_risk 관측 설정.
- 규칙과 문턱은 검증 판 그대로다 (`step5_hybrid.Hybrid`, 맴돌기 8번째, 남은 틱 ≤ 1.5 × 목표까지 지형 시간).
- 방법: Greedy, 순수 300만 PPO, 섞기 주 변형 (가)+(나) `or`, 시간 부족만 `time`. 맴돌기만 변형은 돌리지 않는다.
  고정한 규칙 기반 기준 ChainSurvival d1·EscapeCount v4도 같은 판에서 잰다 (11/29 사용자 결정, 판정에 안 씀).
- 판: 학습 시나리오(후퇴/전진·방사능·CQB) 먼저, 그다음 시험 시나리오(화생방·시가전·건물 화재). 시나리오마다 910000~910199.
  출발지 판정은 판마다 한 번 기록해서(outputs/step5_hybrid_confirm/board_cache) 모든 방법이 재생한다.
- 판정 (묶음마다, 세 시드 평균의 판 단위 재표집 95% 구간): 섞기(주) − Greedy 성공 차이의 하한 > 0이고 사망 차이 ≤ 0
  → "Greedy보다 낫다 (확인됨)", 상한 < 0 → "Greedy보다 못하다", 그 밖 → "구분되지 않는다 (확인되지 않음)".
  주 판정은 학습 시나리오 합이다. 시험 시나리오 합은 "처음 보는 시나리오에서"로 따로 적고 채택에 쓰지 않는다.

실행 (PC):
  python -m ariadne_nav.eval.step5_hybrid_confirm verdicts
  python -m ariadne_nav.eval.step5_hybrid_confirm eval --group train
  python -m ariadne_nav.eval.step5_hybrid_confirm eval --group test
  python -m ariadne_nav.eval.step5_hybrid_confirm summary
  --smoke: 개발 시드(0번대) 몇 개로 코드만 점검한다. 결과는 outputs/step5_hybrid_confirm_smoke/에 쓰고 쓰지 않는다.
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
from ariadne_nav.eval.seeds import V2_SEEDS
from ariadne_nav.eval.step5_diag import _factory, read_rows, run_pool, write_rows
from ariadne_nav.eval.step5_hp_change import map_bootstrap
from ariadne_nav.eval.step5_hybrid import LOOP_COUNT, TIME_MARGIN, Hybrid
from ariadne_nav.eval.step5_long import final_path, kind
from ariadne_nav.eval.step5_recent import loop_flags
from ariadne_nav.hazards.layers import FieldLayer
from ariadne_nav.hazards.model import Damage
from ariadne_nav.rl import board_cache
from ariadne_nav.rl.settings import load_rl_config

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "step5_hybrid_confirm"
SMOKE_OUT = ROOT / "outputs" / "step5_hybrid_confirm_smoke"
CONFIG = "ppo_path_risk"
SEEDS = (0, 1, 2)
TRAIN = ("retreat", "radiation", "cqb")
TEST = ("cbrn", "urban", "fire")
GROUPS = {"train": TRAIN, "test": TEST}
NAMES = {"retreat": "후퇴/전진", "radiation": "방사능", "cqb": "CQB", "cbrn": "화생방", "urban": "시가전", "fire": "건물 화재"}
SMOKE_SEEDS = range(0, 3)
# EscapeCount v2를 잴 때 같은 판에서 돌린 Greedy 기록 (11/5). 다시 돌린 Greedy와 끝·틱이 같아야 한다
V2_RECORDS = {"retreat": "2026-11-05_v2_retreat_results.csv", "cbrn": "2026-11-05_v2_cbrn_results.csv"}
# 고정한 규칙 기반 기준 (11/24, docs/results/2026-11-24_freeze). 11/29 사용자 결정으로 같은 판에서 함께 잰다. 판정에 쓰지 않는다
RULE_BASELINES = {"chain_d1": "ChainSurvival d1", "escape_v4": "EscapeCount v4"}
HEAD = "| 비교 | 성공 | 사망 | 시간 초과 | 얻은 / 잃은 성공 | 성공 짝 비교 |\n|---|---|---|---|---|---|"


def ppo_name(s: int) -> str:
    return f"ppo@B3m_s{s}_final_det"


def hyb_name(s: int, rule: str) -> str:
    return f"hyb@B3m_s{s}_{rule}"


def methods() -> list[tuple[str, Path | None, str | None]]:
    """(이름, 저장본, 섞기 규칙). 시드마다 순수 PPO를 먼저 돌려야 섞기의 재현 확인을 할 수 있다."""
    out: list[tuple[str, Path | None, str | None]] = [("greedy", None, None)]
    for s in SEEDS:
        out += [(ppo_name(s), final_path(s), None), (hyb_name(s, "or"), final_path(s), "or"), (hyb_name(s, "time"), final_path(s), "time")]
    out += [(m, None, None) for m in RULE_BASELINES]  # 느린 규칙은 맨 뒤 (주 판정에 필요한 방법이 먼저 끝나게)
    return out


class Track:
    """고르는 것은 그대로 두고 판단 자리만 적는다 (맴돌기 비율)."""

    def __init__(self, inner):
        self.inner = inner
        self.history: list[tuple[int, tuple[int, int], float]] = []
        self.switched = None

    def act(self, obs, info):
        view = info["view"]
        pos = (int(view.pos[0]), int(view.pos[1]))
        self.history.append((int(info["t"]), pos, float(info["to_goal"][pos])))
        return self.inner.act(obs, info)


def _episode(task: tuple) -> dict[str, Any]:
    method, scenario, seed, verdict, overrides, rule = task
    cfg = load_config(scenario, overrides)
    if method == "greedy" or method in RULE_BASELINES:
        agent, name = Track(make_agent(method, cfg, seed)), method
    elif rule is None:
        agent, name = Track(step5_diag._AGENT), "ppo"
    else:
        agent, name = Hybrid(step5_diag._AGENT, make_agent("greedy", cfg, seed), rule), "ppo"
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
        "method": method, "rule": rule or "", "scenario": scenario, "seed": seed, "outcome": outcome,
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
    return list(SMOKE_SEEDS) if smoke else list(V2_SEEDS)


def cmd_verdicts(workers: int, smoke: bool) -> None:
    root = _out(smoke) / "board_cache"
    for scenario in TRAIN + TEST:
        board_cache.build([scenario], _seeds(smoke), workers, root=root)
    ok = board_cache.verify(list(TRAIN + TEST), _seeds(smoke)[:3], root=root)
    if not ok:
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
    for method, model, rule in methods():
        if model is not None and not model.exists():
            raise SystemExit(f"{method}: 저장본이 없습니다 ({model})")
        if done.get(method, 0) == len(base):
            continue
        if done.get(method, 0):
            raise ValueError(f"{method}: 일부만 기록돼 있습니다. 그 줄을 지우고 다시 돌리세요")
        started = time.perf_counter()
        rows = run_pool([(method, sc, x, v, cfg["overrides"], rule) for sc, x, v in base], _episode, model, workers)
        bad = 0
        if rule is not None:
            s = int(method.split("_s")[1].split("_")[0])
            pure = {(r["scenario"], int(r["seed"])): (r["outcome"], int(r["ticks"]))
                    for r in read_rows(path) if r["method"] == ppo_name(s)}
            bad = sum(pure[(r["scenario"], r["seed"])] != (r["outcome"], r["ticks"]) for r in rows if not r["switched"])
        for r in rows:
            r.update(model=str(model or ""), group=group, boards="smoke" if smoke else "910000")
        write_rows(path, rows, append=True)
        c = Counter(kind(r["outcome"]) for r in rows)
        extra = f", 넘긴 판 {sum(r['switched'] for r in rows)}, 넘기지 않은 판 중 순수 PPO와 다른 판 {bad}" if rule else ""
        print(f"[{group}] {method}: 성공 {c['성공']} 사망 {c['사망']} 시간 초과 {c['시간 초과']}{extra}"
              f" ({time.perf_counter() - started:.0f}초)", flush=True)
        if bad:
            raise SystemExit(f"{method}: 넘기지 않은 판이 순수 PPO와 {bad}판 다릅니다. 멈추고 확인합니다")


# 요약 ----------------------------------------------------------------------------------------


def classify(lo: float, hi: float, death_diff: float, against: str = "Greedy") -> str:
    """PROGRESS.md 11/29 "섞기 새 판 확인 계획"의 규칙."""
    if lo > 0 and death_diff <= 0:
        return f"{against}보다 낫다 (확인됨)"
    if hi < 0:
        return f"{against}보다 못하다"
    return "구분되지 않는다 (확인되지 않음)"


def _by(rows: list[dict[str, str]], method: str, scenarios: tuple[str, ...]) -> dict[tuple[str, int], dict[str, str]]:
    return {(r["scenario"], int(r["seed"])): r for r in rows if r["method"] == method and r["scenario"] in scenarios}


def _count(rs: dict, keys: list) -> dict[str, int]:
    c = Counter(kind(rs[k]["outcome"]) for k in keys)
    return {k: c[k] for k in ("성공", "사망", "시간 초과")}


def _pair(new: dict, old: dict, keys: list) -> dict[str, Any]:
    a, b = _count(old, keys), _count(new, keys)
    gain = sum(new[k]["outcome"] == "SUCCESS" and old[k]["outcome"] != "SUCCESS" for k in keys)
    loss = sum(old[k]["outcome"] == "SUCCESS" and new[k]["outcome"] != "SUCCESS" for k in keys)
    p = Paired(int(gain), int(loss), len(keys))
    lo, hi = p.interval
    return {**{f"old_{k}": v for k, v in a.items()}, **{f"new_{k}": v for k, v in b.items()},
            "얻은 성공": int(gain), "잃은 성공": int(loss), "짝 비교": f"{p.difference:+.1%} [{lo:+.1%}, {hi:+.1%}] p={p.p_value:.3f}"}


def _line(name: str, st: dict[str, Any]) -> str:
    return (f"| {name} | {st['old_성공']} → {st['new_성공']} | {st['old_사망']} → {st['new_사망']} | "
            f"{st['old_시간 초과']} → {st['new_시간 초과']} | {st['얻은 성공']} / {st['잃은 성공']} | {st.get('짝 비교', '')} |")


def compare(rows: list[dict[str, str]], scenarios: tuple[str, ...], new_of, old_of, against: str = "Greedy") -> dict[str, Any]:
    """new_of(s), old_of(s): 시드 s의 방법 이름. 세 시드를 판마다 짝지은 수치와 재표집 구간."""
    new = {s: _by(rows, new_of(s), scenarios) for s in SEEDS}
    old = {s: _by(rows, old_of(s), scenarios) for s in SEEDS}
    keys = sorted(new[SEEDS[0]])
    if not keys or any(set(new[s]) != set(keys) or set(old[s]) != set(keys) for s in SEEDS):
        raise ValueError(f"{scenarios}: 방법마다 판이 다릅니다")
    succ = lambda r: float(r["outcome"] == "SUCCESS")  # noqa: E731
    dead = lambda r: float(r["outcome"].startswith("DEAD"))  # noqa: E731
    d_succ = {k: float(np.mean([succ(new[s][k]) - succ(old[s][k]) for s in SEEDS])) for k in keys}
    d_dead = {k: float(np.mean([dead(new[s][k]) - dead(old[s][k]) for s in SEEDS])) for k in keys}
    per_seed = {s: _pair(new[s], old[s], keys) for s in SEEDS}
    total = {k: sum(per_seed[s][k] for s in SEEDS) for k in per_seed[SEEDS[0]] if isinstance(per_seed[SEEDS[0]][k], int)}
    sd, slo, shi = map_bootstrap(d_succ)
    dd, dlo, dhi = map_bootstrap(d_dead)
    loop = {s: float(np.mean([float(new[s][k]["loop_share"]) for k in keys])) for s in SEEDS}
    return {"boards": len(keys), "시드별": per_seed, "합": total, "성공 차이": [sd, slo, shi], "사망 차이": [dd, dlo, dhi],
            "분류": classify(slo, shi, dd, against), "맴돌기 판단 비율": loop,
            "검증 판 규칙": all_seed_rule(per_seed, total)}


def single(rows: list[dict[str, str]], scenarios: tuple[str, ...], new: str, old: str) -> dict[str, Any]:
    """시드가 없는 두 방법(규칙 기반)을 판마다 짝짓는다."""
    a, b = _by(rows, new, scenarios), _by(rows, old, scenarios)
    keys = sorted(a)
    if not keys or set(a) != set(b):
        raise ValueError(f"{scenarios}: {new}와 {old}의 판이 다릅니다")
    return {"boards": len(keys), **_pair(a, b, keys)}


def all_seed_rule(per_seed: dict[int, dict[str, Any]], total: dict[str, Any]) -> str:
    """검증 판에서 쓴 규칙(시드마다 성공 > Greedy, 사망 ≤ Greedy). 함께 보고만 한다."""
    ok = sum(st["new_성공"] > st["old_성공"] and st["new_사망"] <= st["old_사망"] for st in per_seed.values())
    whole = total["new_성공"] > total["old_성공"] and total["new_사망"] <= total["old_사망"]
    return f"시드 {ok}/{len(per_seed)} 만족, 합 {'만족' if whole else '불만족'}"


def _fmt(title: str, st: dict[str, Any]) -> list[str]:
    sd, slo, shi = st["성공 차이"]
    dd, dlo, dhi = st["사망 차이"]
    lines = [f"\n#### {title} ({st['boards']}판 × 시드 3)", HEAD]
    for s in SEEDS:
        lines.append(_line(f"시드 {s}", st["시드별"][s]))
    lines.append(_line("세 시드 합", st["합"]))
    lines.append(f"- 성공 차이 (판 단위 재표집): {sd:+.1%} [{slo:+.1%}, {shi:+.1%}], 사망 차이 {dd:+.1%} [{dlo:+.1%}, {dhi:+.1%}]")
    lines.append(f"- 분류: **{st['분류']}** / 검증 판 규칙: {st['검증 판 규칙']}")
    return lines


def _switches(rows: list[dict[str, str]], scenarios: tuple[str, ...], rule: str) -> dict[str, Any]:
    mine = [r for r in rows if r["rule"] == rule and r["scenario"] in scenarios]
    sw = [r for r in mine if r["switched"] == "True"]
    trans = {}
    for s in SEEDS:
        pure = _by(rows, ppo_name(s), scenarios)
        for r in (x for x in sw if x["method"] == hyb_name(s, rule)):
            key = (kind(pure[(r["scenario"], int(r["seed"]))]["outcome"]), kind(r["outcome"]))
            trans[key] = trans.get(key, 0) + 1
    return {"판": len(mine), "넘긴 판": len(sw), "이유": dict(Counter(r["switch_reason"] for r in sw)),
            "넘긴 시점 중앙값": float(np.median([float(r["switch_frac"]) for r in sw])) if sw else None,
            "순수 PPO 끝 → 넘긴 뒤 끝": {f"{a} → {b}": n for (a, b), n in sorted(trans.items())}}


def _v2_check(rows: list[dict[str, str]]) -> dict[str, str]:
    out = {}
    for scenario, name in V2_RECORDS.items():
        old = {e.seed: (e.outcome.name, e.ticks) for e in read_results(ROOT / "docs" / "results" / name) if e.method == "greedy"}
        new = {int(r["seed"]): (r["outcome"], int(r["ticks"])) for r in rows if r["method"] == "greedy" and r["scenario"] == scenario}
        common = [s for s in new if s in old]
        if common:
            out[scenario] = f"{sum(new[s] == old[s] for s in common)}/{len(common)}"
    return out


def cmd_summary(smoke: bool) -> None:
    out = _out(smoke)
    lines = [f"# Step 5 섞기 새 판 확인 (11/29, 910000~910199, 결정적){' (코드 점검, 결과 아님)' if smoke else ''}", "",
             f"규칙은 검증 판 그대로다: 맴돌기 판단 {LOOP_COUNT}번째 또는 남은 틱 ≤ {TIME_MARGIN} × 목표까지 지형 시간이면 Greedy에게 넘긴다.",
             "판정 규칙은 PROGRESS.md 11/29 \"섞기 새 판 확인 계획\"에 판을 열기 전에 적었다."]
    verdict: dict[str, Any] = {"loop_count": LOOP_COUNT, "time_margin": TIME_MARGIN}
    for group, scenarios in GROUPS.items():
        rows = read_rows(out / f"{group}_episodes.csv")
        have = Counter(r["method"] for r in rows)
        if len({have.get(m, 0) for m, _, _ in methods()}) != 1 or not rows:
            lines.append(f"\n## {'학습' if group == 'train' else '시험'} 시나리오: 아직 다 돌지 않았다 ({dict(have)})")
            continue
        title = "주 판정: 학습 시나리오 합" if group == "train" else "처음 보는 시나리오(시험 시나리오) 합 (채택에 안 씀)"
        g = lambda s: "greedy"  # noqa: E731
        entry: dict[str, Any] = {}
        entry["섞기 대 Greedy"] = compare(rows, scenarios, lambda s: hyb_name(s, "or"), g)
        entry["섞기 대 순수 PPO"] = compare(rows, scenarios, lambda s: hyb_name(s, "or"), ppo_name, "순수 PPO")
        entry["시간 부족만 대 Greedy"] = compare(rows, scenarios, lambda s: hyb_name(s, "time"), g)
        entry["시간 부족만 대 순수 PPO"] = compare(rows, scenarios, lambda s: hyb_name(s, "time"), ppo_name, "순수 PPO")
        entry["순수 PPO 대 Greedy"] = compare(rows, scenarios, ppo_name, g)
        for m, label in RULE_BASELINES.items():
            b = lambda s, m=m: m  # noqa: E731
            entry[f"섞기 대 {label}"] = compare(rows, scenarios, lambda s: hyb_name(s, "or"), b, label)
            entry[f"순수 PPO 대 {label}"] = compare(rows, scenarios, ppo_name, b, label)
            entry[f"{label} 대 Greedy"] = single(rows, scenarios, m, "greedy")
        entry["판정"] = entry["섞기 대 Greedy"]["분류"]
        lines += [f"\n## {title}: **{entry['판정']}**"]
        lines += _fmt("섞기 (주) 대 Greedy [판정]", entry["섞기 대 Greedy"])
        lines += _fmt("섞기 (주) 대 순수 300만 PPO", entry["섞기 대 순수 PPO"])
        lines += _fmt("시간 부족만 대 Greedy", entry["시간 부족만 대 Greedy"])
        lines += _fmt("시간 부족만 대 순수 300만 PPO", entry["시간 부족만 대 순수 PPO"])
        lines += _fmt("순수 300만 PPO 대 Greedy", entry["순수 PPO 대 Greedy"])
        lines.append("\n#### 고정한 규칙 기반 기준과 (11/29 사용자 결정, 판정에 안 씀)")
        for m, label in RULE_BASELINES.items():
            st = entry[f"{label} 대 Greedy"]
            lines.append(f"- {label} 대 Greedy: 성공 {st['old_성공']} → {st['new_성공']}, 사망 {st['old_사망']} → {st['new_사망']}, "
                         f"시간 초과 {st['old_시간 초과']} → {st['new_시간 초과']}, 얻은 / 잃은 {st['얻은 성공']} / {st['잃은 성공']}, {st['짝 비교']}")
        for m, label in RULE_BASELINES.items():
            lines += _fmt(f"섞기 (주) 대 {label}", entry[f"섞기 대 {label}"])
            lines += _fmt(f"순수 300만 PPO 대 {label}", entry[f"순수 PPO 대 {label}"])
        lines.append("\n#### 시나리오별 (판정에 안 씀)")
        entry["시나리오별"] = {}
        for sc in scenarios:
            st = {"섞기 대 Greedy": compare(rows, (sc,), lambda s: hyb_name(s, "or"), g),
                  "순수 PPO 대 Greedy": compare(rows, (sc,), ppo_name, g)}
            entry["시나리오별"][NAMES[sc]] = st
            lines += _fmt(f"{NAMES[sc]}: 섞기 대 Greedy", st["섞기 대 Greedy"])
            lines += _fmt(f"{NAMES[sc]}: 순수 PPO 대 Greedy", st["순수 PPO 대 Greedy"])
        for rule in ("or", "time"):
            sw = _switches(rows, scenarios, rule)
            entry[f"넘긴 판 ({rule})"] = sw
            lines.append(f"\n넘긴 판 ({'주' if rule == 'or' else '시간 부족만'}): {sw['넘긴 판']}/{sw['판']}, 이유 {sw['이유']}, "
                         f"넘긴 시점 중앙값 {sw['넘긴 시점 중앙값']}, 순수 PPO 끝 → 넘긴 뒤 끝 {sw['순수 PPO 끝 → 넘긴 뒤 끝']}")
        if group == "train":
            verdict["판정"] = entry["판정"]
        verdict[group] = entry
    if not smoke:
        all_rows = read_rows(out / "train_episodes.csv") + read_rows(out / "test_episodes.csv")
        verdict["Greedy 기록 일치 (v2 평가 11/5)"] = _v2_check(all_rows)
        lines.append(f"\nGreedy가 11/5 v2 평가 기록과 끝·틱이 같은 판: {verdict['Greedy 기록 일치 (v2 평가 11/5)']}")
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
