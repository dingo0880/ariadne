"""Step 5 넘기기 학습 M (11/29 사용자 결정, CLAUDE.md 9장 "맡기기 행동").

M = B + 행동 3개 (Greedy·d1·v4에게 이번 판단 맡기기). 학습은
  python -m ariadne_nav.rl.train --config ppo_split_delegate --run-seed s --name split_M_seed{s} --steps 400000
      --save-every 50000 --probe --init-from <B와 같은 학습 전 모델> --init-pad-new-inputs
판정 규칙은 PROGRESS.md 11/29 "넘기기 학습 M 계획"에 먼저 적었다.

- 평가: 시드 0·1·2의 `final.zip`을 혼합 검증 판(2000000~2000099, 300판)에서 결정적으로.
- B: 같은 시드의 40만 B 기록(11/25, `ppo@B_s{s}_det`)과 판마다 짝짓는다. 판정은 채택 기준(`step5_long.judge`)이다.
- 함께 보고: Greedy와, 시나리오별, 맡긴 판단 비율(규칙별·시나리오별), 맴돌기 판단 비율.
- 비교 전용 판, 합격 판정용 판, 시험 판은 쓰지 않는다.

실행 (PC):
  python -m ariadne_nav.eval.step5_delegate eval
  python -m ariadne_nav.eval.step5_delegate summary
결과: outputs/step5_delegate/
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

from ariadne_nav.eval import step5_diag
from ariadne_nav.eval.runner import play
from ariadne_nav.eval.step5_diag import NAMES, _factory, _sample_key, boards, read_rows, run_pool, write_rows
from ariadne_nav.eval.step5_hp_change import map_bootstrap
from ariadne_nav.eval.step5_long import HEAD, SCENARIOS, SEEDS, VAL_B40, VAL_GREEDY, _by, _line, _sum, judge, kind, pair
from ariadne_nav.eval.step5_recent import Recorder, loop_flags
from ariadne_nav.rl.settings import load_rl_config

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "step5_delegate"
RUNS = ROOT / "outputs" / "rl"
CONFIG = "ppo_split_delegate"


def model_path(seed: int) -> Path:
    return RUNS / f"split_M_seed{seed}" / "final.zip"


def method_name(seed: int) -> str:
    return f"ppo@M_s{seed}_det"


class Counting(Recorder):
    """판단 자리를 적고, 정책이 맡긴 판단을 규칙별로 센다."""

    def __init__(self, inner, rules: list[str]):
        super().__init__(inner)
        self.rules = rules
        self.delegated: Counter = Counter()

    def act(self, obs: dict[str, np.ndarray], info: dict[str, Any]) -> int:
        action = super().act(obs, info)
        k = len(info["action_mask"])
        if action >= k:
            self.delegated[self.rules[action - k]] += 1
        return action


def _episode(task: tuple) -> dict[str, Any]:
    method, scenario, seed, verdict, overrides = task
    rules = list(overrides["action"]["delegate"])
    agent = Counting(step5_diag._AGENT, rules)
    agent.begin(_sample_key(scenario, seed))
    started = time.perf_counter()
    episode, env, _ = play(scenario, "ppo", seed, overrides, agent=agent, world_factory=_factory(verdict))
    flags = loop_flags(agent.history)
    n = len(agent.history)
    return {
        "method": method, "scenario": scenario, "seed": seed, "outcome": episode.outcome.name, "ticks": episode.ticks,
        "hp": round(episode.hp, 2), "decisions": episode.decisions, "killer": episode.killer or "",
        "loop_decisions": int(sum(flags)), "loop_share": round(sum(flags) / max(len(flags), 1), 4),
        **{f"delegated_{r}": agent.delegated[r] for r in rules}, "policy_decisions": n,
        "seconds": round(time.perf_counter() - started, 2),
    }


def cmd_eval(workers: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "val_episodes.csv"
    done = Counter(r["method"] for r in read_rows(path))
    cfg = load_rl_config(CONFIG)
    base = boards(cfg, role="validation")
    for s in SEEDS:
        model, method = model_path(s), method_name(s)
        info = model.parent / "run.json"
        if not model.exists() or json.loads(info.read_text(encoding="utf-8")).get("status") != "complete":
            print(f"{method}: 학습이 끝나지 않아 건너뜀 ({model.parent})", flush=True)
            continue
        if done.get(method, 0) == len(base):
            continue
        if done.get(method, 0):
            raise ValueError(f"{method}: 일부만 기록돼 있습니다. 그 줄을 지우고 다시 돌리세요")
        started = time.perf_counter()
        rows = run_pool([(method, sc, seed, v, cfg["overrides"]) for sc, seed, v in base], _episode, model, workers)
        for row in rows:
            row.update(model=str(model), seed_run=s, boards="validation")
        write_rows(path, rows, append=True)
        c = Counter(kind(row["outcome"]) for row in rows)
        share = sum(sum(int(row[k]) for k in row if k.startswith("delegated_")) for row in rows) / max(sum(int(r["policy_decisions"]) for r in rows), 1)
        print(f"{method}: 성공 {c['성공']} 사망 {c['사망']} 시간 초과 {c['시간 초과']}, 맡긴 판단 {share:.1%} "
              f"({time.perf_counter() - started:.0f}초)", flush=True)
    cmd_summary()


def _boot(new_by: dict[int, dict], old_by: dict[int, dict]) -> list[float]:
    keys = sorted(new_by[SEEDS[0]])
    diffs = {k: float(np.mean([float(new_by[s][k]["outcome"] == "SUCCESS") - float(old_by[s][k]["outcome"] == "SUCCESS")
                               for s in SEEDS])) for k in keys}
    return list(map_bootstrap(diffs))


def _delegation(rows: list[dict[str, str]]) -> dict[str, dict[str, float]]:
    """시나리오별·규칙별 맡긴 판단 비율."""
    out: dict[str, dict[str, float]] = {}
    cols = sorted(k for k in rows[0] if k.startswith("delegated_"))
    for sc in [*SCENARIOS, "합"]:
        mine = [r for r in rows if sc == "합" or r["scenario"] == sc]
        total = max(sum(int(r["policy_decisions"]) for r in mine), 1)
        out[NAMES.get(sc, sc)] = {c.removeprefix("delegated_"): sum(int(r[c]) for r in mine) / total for c in cols}
    return out


def cmd_summary() -> None:
    rows = read_rows(OUT / "val_episodes.csv")
    b40 = read_rows(VAL_B40)
    greedy = _by(read_rows(VAL_GREEDY), "greedy")
    old_by = {s: _by(b40, f"ppo@B_s{s}_det") for s in SEEDS}
    new_by = {s: _by(rows, method_name(s)) for s in SEEDS}
    lines = ["# Step 5 넘기기 학습 M (11/29, 40만 판단, 혼합 검증 판 300판, 결정적)", ""]
    if any(len(new_by[s]) != len(greedy) for s in SEEDS):
        lines.append(f"세 시드가 다 평가되지 않았다 ({[len(new_by[s]) for s in SEEDS]})")
        for s in SEEDS:
            if len(new_by[s]) == len(greedy):
                lines.append(_line(f"시드 {s}: B → M", pair(new_by[s], old_by[s])))
        text = "\n".join(lines)
        print(text)
        (OUT / "summary.md").write_text(text + "\n", encoding="utf-8")
        return
    lines += ["## M 대 40만 B", HEAD]
    per_seed = {s: pair(new_by[s], old_by[s]) for s in SEEDS}
    for s in SEEDS:
        lines.append(_line(f"시드 {s}: B → M", per_seed[s]))
    total = _sum(list(per_seed.values()))
    d, lo, hi = _boot(new_by, old_by)
    lines.append(_line("세 시드 합", total) + f" 지도별 재표집 {d:+.1%} [{lo:+.1%}, {hi:+.1%}]")
    verdict: dict[str, Any] = judge(per_seed, total)
    verdict.update({"시드별": per_seed, "세 시드 합": {**total, "지도별 재표집": [d, lo, hi]}})
    lines.append(f"\n**판정 (PROGRESS.md 11/29 규칙): {verdict['판정']}** (시드별 만족 {verdict['시드별 만족']})")
    lines.append("맴돌기 판단 비율 B → M: " + "; ".join(
        f"시드 {s} {per_seed[s]['loop_old']:.1%} → {per_seed[s]['loop_new']:.1%}" for s in SEEDS))
    lines += ["", "시나리오별 (세 시드 합, 판정에 안 씀):", HEAD]
    for sc in SCENARIOS:
        sts = [pair({k: x for k, x in new_by[s].items() if k[0] == sc}, {k: x for k, x in old_by[s].items() if k[0] == sc}) for s in SEEDS]
        lines.append(_line(NAMES[sc], _sum(sts)))
    lines += ["", "Greedy와 (판정에 안 씀):", HEAD]
    vs_g = {s: pair(new_by[s], greedy) for s in SEEDS}
    d, lo, hi = _boot(new_by, {s: greedy for s in SEEDS})
    lines.append(_line("세 시드 합: Greedy → M", _sum(list(vs_g.values()))) + f" 지도별 재표집 {d:+.1%} [{lo:+.1%}, {hi:+.1%}]")
    verdict["Greedy 대비 합"] = {**_sum(list(vs_g.values())), "지도별 재표집": [d, lo, hi]}
    deleg = {s: _delegation([r for r in rows if r["method"] == method_name(s)]) for s in SEEDS}
    verdict["맡긴 판단 비율"] = deleg
    lines += ["", "맡긴 판단 비율 (정책 판단 중, 판정에 안 씀):"]
    for s in SEEDS:
        lines.append(f"- 시드 {s}: " + "; ".join(f"{sc} " + ", ".join(f"{r} {v:.1%}" for r, v in by.items()) for sc, by in deleg[s].items()))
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
