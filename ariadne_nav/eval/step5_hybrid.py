"""Step 5 성능 개선 1번: 학습 없이 섞기 (11/29). 재학습은 없다.

300만 PPO(B 시드 0·1·2의 마지막 저장본, 결정적)가 평소에 고르고, 다음 조건이 처음 맞는 판단부터
그 판이 끝날 때까지 Greedy가 고른다. 한 번 넘기면 PPO로 돌아가지 않는다. 판정 규칙은 PROGRESS.md 11/29에 먼저 적었다.

- (가) 맴돌기: 맴돌기 규칙(11/21, `step5_recent.loop_flags`)에 걸린 판단이 그 판에서 LOOP_COUNT번째가 된다.
- (나) 시간 부족: 남은 틱 ≤ TIME_MARGIN × 지금 칸에서 목표까지 지형 시간.
둘 다 공개 정보다 (내 이동 기록, 남은 시간, 공개 지형). 변형은 (가)+(나) [주], (가)만, (나)만이다.

이 규칙은 결과를 본 뒤 만들었다. 검증 판 결과는 낙관적이고, 확인은 새 판에서 해야 한다 (사용자가 정함).
쓰는 판은 혼합 검증 판(2000000~2000099, 300판)뿐이다.

실행 (PC):
  python -m ariadne_nav.eval.step5_hybrid eval
  python -m ariadne_nav.eval.step5_hybrid summary
결과: outputs/step5_hybrid/
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from ariadne_nav.config import load_config
from ariadne_nav.eval import step5_diag
from ariadne_nav.eval.runner import make_agent, play
from ariadne_nav.eval.step5_diag import NAMES, _factory, _sample_key, boards, read_rows, run_pool, write_rows
from ariadne_nav.eval.step5_long import OUT as LONG_OUT
from ariadne_nav.eval.step5_long import SCENARIOS, SEEDS, VAL_GREEDY, _by, _line, _sum, final_path, kind, pair
from ariadne_nav.eval.step5_hp_change import map_bootstrap
from ariadne_nav.eval.step5_recent import loop_flags
from ariadne_nav.rl.settings import load_rl_config

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "step5_hybrid"
CONFIG = "ppo_path_risk"  # B와 같은 관측 설정 (평가용)
PPO_VAL = LONG_OUT / "val_checkpoints.csv"  # 순수 300만 PPO 기록 (ppo@B3m_s{s}_final_det)
LOOP_COUNT = 8
TIME_MARGIN = 1.5
RULES = ("or", "loop", "time")  # 주 변형이 맨 앞
RULE_NAMES = {"or": "맴돌기 또는 시간 부족 [주]", "loop": "맴돌기만", "time": "시간 부족만"}
HEAD = "| 비교 | 성공 | 사망 | 시간 초과 | 얻은 / 잃은 성공 | 성공 짝 비교 |\n|---|---|---|---|---|---|"


class Hybrid:
    """PPO가 고르다가 조건이 맞으면 그 판이 끝날 때까지 Greedy에게 넘긴다."""

    def __init__(self, inner, greedy, rule: str):
        if rule not in RULES:
            raise ValueError(f"모르는 규칙: {rule}")
        self.inner, self.greedy, self.rule = inner, greedy, rule
        self.history: list[tuple[int, tuple[int, int], float]] = []
        self.loops = 0
        self.switched: tuple[int, int, str] | None = None  # (판단 번호, 틱, 이유)

    def begin(self, key: int) -> None:
        if hasattr(self.inner, "begin"):
            self.inner.begin(key)

    def act(self, obs: dict[str, np.ndarray], info: dict[str, Any]) -> int:
        view = info["view"]
        pos = (int(view.pos[0]), int(view.pos[1]))
        to_goal = float(info["to_goal"][pos])
        self.history.append((int(info["t"]), pos, to_goal))
        if loop_flags(self.history)[-1]:
            self.loops += 1
        if self.switched is None:
            reasons = []
            if self.rule in ("or", "loop") and self.loops >= LOOP_COUNT:
                reasons.append("loop")
            if self.rule in ("or", "time") and math.isfinite(to_goal) and view.deadline_ticks <= TIME_MARGIN * to_goal:
                reasons.append("time")
            if reasons:
                self.switched = (len(self.history) - 1, int(info["t"]), "+".join(reasons))
        return (self.inner if self.switched is None else self.greedy).act(obs, info)


def _episode(task: tuple) -> dict[str, Any]:
    method, scenario, seed, verdict, overrides, rule = task
    cfg = load_config(scenario, overrides)
    agent = Hybrid(step5_diag._AGENT, make_agent("greedy", cfg, seed), rule)
    agent.begin(_sample_key(scenario, seed))
    started = time.perf_counter()
    episode, env, _ = play(scenario, "ppo", seed, overrides, agent=agent, world_factory=_factory(verdict))
    flags = loop_flags(agent.history)
    sw = agent.switched
    return {
        "method": method, "rule": rule, "scenario": scenario, "seed": seed, "outcome": episode.outcome.name,
        "ticks": episode.ticks, "hp": round(episode.hp, 2), "decisions": episode.decisions, "killer": episode.killer or "",
        "loop_decisions": int(sum(flags)), "loop_share": round(sum(flags) / max(len(flags), 1), 4),
        "switched": sw is not None, "switch_reason": sw[2] if sw else "",
        "switch_decision": sw[0] if sw else "", "switch_frac": round(sw[1] / env.world.max_ticks, 3) if sw else "",
        "seconds": round(time.perf_counter() - started, 2),
    }


def method_name(seed: int, rule: str) -> str:
    return f"hyb@B3m_s{seed}_{rule}"


def cmd_eval(workers: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "val_episodes.csv"
    done = Counter(r["method"] for r in read_rows(path))
    cfg = load_rl_config(CONFIG)
    base = boards(cfg, role="validation")
    ppo_rows = read_rows(PPO_VAL)
    for s in SEEDS:
        model = final_path(s)
        pure = {(r["scenario"], int(r["seed"])): (r["outcome"], int(r["ticks"]))
                for r in ppo_rows if r["method"] == f"ppo@B3m_s{s}_final_det"}
        if len(pure) != len(base):
            raise SystemExit(f"시드 {s}: 순수 300만 PPO 기록이 {len(pure)}판입니다 ({PPO_VAL})")
        for rule in RULES:
            method = method_name(s, rule)
            if done.get(method, 0) == len(base):
                continue
            if done.get(method, 0):
                raise ValueError(f"{method}: 일부만 기록돼 있습니다. 그 줄을 지우고 다시 돌리세요")
            started = time.perf_counter()
            rows = run_pool([(method, sc, seed, v, cfg["overrides"], rule) for sc, seed, v in base], _episode, model, workers)
            # 넘기지 않은 판은 순수 PPO와 끝·틱이 같아야 한다
            bad = sum(pure[(r["scenario"], r["seed"])] != (r["outcome"], r["ticks"]) for r in rows if not r["switched"])
            for r in rows:
                r.update(model=str(model), seed_run=s, boards="validation",
                         reproduced="" if r["switched"] else pure[(r["scenario"], r["seed"])] == (r["outcome"], r["ticks"]))
            write_rows(path, rows, append=True)
            c = Counter(kind(r["outcome"]) for r in rows)
            print(f"{method}: 성공 {c['성공']} 사망 {c['사망']} 시간 초과 {c['시간 초과']}, 넘긴 판 {sum(r['switched'] for r in rows)}"
                  f" ({time.perf_counter() - started:.0f}초), 넘기지 않은 판 중 순수 PPO와 다른 판 {bad}", flush=True)
            if bad:
                raise SystemExit(f"{method}: 넘기지 않은 판이 순수 PPO 기록과 {bad}판 다릅니다. 멈추고 확인합니다")
    cmd_summary()


def judge(per_seed: dict[int, dict[str, Any]], total: dict[str, Any]) -> dict[str, Any]:
    """PROGRESS.md 11/29 규칙. old = Greedy, new = 섞기. 시드마다 성공 > Greedy, 사망 ≤ Greedy."""
    ok = {s: st["new_성공"] > st["old_성공"] and st["new_사망"] <= st["old_사망"] for s, st in per_seed.items()}
    whole = total["new_성공"] > total["old_성공"] and total["new_사망"] <= total["old_사망"]
    if whole and sum(ok.values()) >= 2:
        text = "검증 판에서 Greedy보다 낫다"
    elif whole:
        text = "합에서는 낫지만 시드별로 엇갈린다 (불확실)"
    else:
        text = "Greedy보다 낫지 않다"
    return {"시드별 만족": {str(s): v for s, v in ok.items()}, "세 시드 합 만족": whole, "판정": text}


def _boot(new_by: dict[int, dict], old_by: dict[int, dict]) -> list[float]:
    keys = sorted(new_by[SEEDS[0]])
    diffs = {k: float(np.mean([float(new_by[s][k]["outcome"] == "SUCCESS") - float(old_by[s][k]["outcome"] == "SUCCESS")
                               for s in SEEDS])) for k in keys}
    return list(map_bootstrap(diffs))


def cmd_summary() -> None:
    rows = read_rows(OUT / "val_episodes.csv")
    greedy = _by(read_rows(VAL_GREEDY), "greedy")
    ppo_rows = read_rows(PPO_VAL)
    pure = {s: _by(ppo_rows, f"ppo@B3m_s{s}_final_det") for s in SEEDS}
    lines = ["# Step 5 성능 개선 1번: 학습 없이 섞기 (11/29, 혼합 검증 판 300판, 결정적)", "",
             f"300만 PPO가 고르다가 맴돌기 판단 {LOOP_COUNT}번째 또는 남은 틱 ≤ {TIME_MARGIN} × 목표까지 지형 시간이면 Greedy에게 넘긴다.",
             "**결과를 본 뒤 만든 규칙이라 이 판의 결과는 낙관적이다.**", ""]
    verdict: dict[str, Any] = {"loop_count": LOOP_COUNT, "time_margin": TIME_MARGIN}
    for rule in RULES:
        hyb = {s: _by(rows, method_name(s, rule)) for s in SEEDS}
        if any(len(h) != len(greedy) for h in hyb.values()):
            continue
        g_by = {s: greedy for s in SEEDS}
        lines += [f"## {RULE_NAMES[rule]}", "", "Greedy → 섞기:", HEAD]
        per_seed = {s: pair(hyb[s], greedy) for s in SEEDS}
        for s in SEEDS:
            lines.append(_line(f"시드 {s}", per_seed[s]))
        total = _sum(list(per_seed.values()))
        d, lo, hi = _boot(hyb, g_by)
        lines.append(_line("세 시드 합", total) + f" 지도별 재표집 {d:+.1%} [{lo:+.1%}, {hi:+.1%}]")
        entry: dict[str, Any] = {"Greedy 대비 시드별": per_seed, "Greedy 대비 합": {**total, "지도별 재표집": [d, lo, hi]}}
        if rule == "or":
            entry.update(judge(per_seed, total))
            lines.append(f"\n**판정 (PROGRESS.md 11/29 규칙): {entry['판정']}** (시드별 만족 {entry['시드별 만족']})")
        lines += ["", "순수 300만 PPO → 섞기:", HEAD]
        vs_ppo = {s: pair(hyb[s], pure[s]) for s in SEEDS}
        for s in SEEDS:
            lines.append(_line(f"시드 {s}", vs_ppo[s]))
        tot_ppo = _sum(list(vs_ppo.values()))
        d, lo, hi = _boot(hyb, pure)
        lines.append(_line("세 시드 합", tot_ppo) + f" 지도별 재표집 {d:+.1%} [{lo:+.1%}, {hi:+.1%}]")
        entry["PPO 대비 합"] = {**tot_ppo, "지도별 재표집": [d, lo, hi]}
        lines += ["", "시나리오별 (세 시드 합, Greedy → 섞기):", HEAD]
        for sc in SCENARIOS:
            sts = [pair({k: v for k, v in hyb[s].items() if k[0] == sc}, {k: v for k, v in greedy.items() if k[0] == sc}) for s in SEEDS]
            lines.append(_line(NAMES[sc], _sum(sts)))
        # 넘긴 판: 순수 PPO의 끝별로 넘긴 수와 넘긴 뒤의 끝
        mine = [r for r in rows if r["rule"] == rule]
        sw = [r for r in mine if r["switched"] == "True"]
        reasons = Counter(r["switch_reason"] for r in sw)
        lines += ["", f"넘긴 판 {len(sw)}/{len(mine)} (이유 {dict(reasons)}), 넘긴 시점(판 시간 비율) 중앙값 "
                  f"{np.median([float(r['switch_frac']) for r in sw]):.2f}" if sw else f"넘긴 판 0/{len(mine)}", "",
                  "| 순수 PPO 끝 | 판 | 넘긴 판 | 넘긴 뒤 성공 / 사망 / 시간 초과 |", "|---|---|---|---|"]
        trans: dict[str, Any] = {}
        for k_old in ("성공", "사망", "시간 초과"):
            keys = [(r, s) for s in SEEDS for r in [x for x in mine if x["seed_run"] == str(s)]
                    if kind(pure[s][(r["scenario"], r["seed"])]["outcome"]) == k_old]
            moved = [r for r, _ in keys if r["switched"] == "True"]
            c = Counter(kind(r["outcome"]) for r in moved)
            lines.append(f"| {k_old} | {len(keys)} | {len(moved)} | {c['성공']} / {c['사망']} / {c['시간 초과']} |")
            trans[k_old] = {"판": len(keys), "넘긴 판": len(moved), **{f"넘긴 뒤 {k}": c[k] for k in ("성공", "사망", "시간 초과")}}
        entry["넘긴 판"] = {"수": len(sw), "이유": dict(reasons), "순수 PPO 끝별": trans}
        verdict[rule] = entry
        lines.append("")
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
