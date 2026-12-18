"""Step 5 시간 실드 (11/30 사용자 요청). 300만 PPO의 행동 마스크에서 늦는 후보를 뺀다. 학습은 하지 않는다.

늦는 후보 = 도착 틱 + 지형 기준 목표까지 시간 > 남은 틱 (규칙들이 쓰는 것과 같은 계산, 공개 정보).
모든 후보가 늦으면 규칙과 같이 가장 빨리 닿는 후보 하나만 남긴다. 어디로 갈지는 여전히 PPO가 고른다.
판정 규칙은 PROGRESS.md 11/30 "시간 실드 계획"에 평가 전에 적었다.

실행 (PC):
  python -m ariadne_nav.eval.step5_shield eval
  python -m ariadne_nav.eval.step5_shield summary
결과: outputs/step5_shield/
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

from ariadne_nav.agents.chain_survival import ChainSurvival
from ariadne_nav.config import load_config
from ariadne_nav.eval import step5_diag
from ariadne_nav.eval.runner import play
from ariadne_nav.eval.step5_delegate import _boot
from ariadne_nav.eval.step5_diag import NAMES, _factory, boards, read_rows, run_pool, write_rows
from ariadne_nav.eval.step5_long import HEAD, SCENARIOS, SEEDS, VAL_GREEDY, _by, _line, _sum, final_path, judge, kind, pair
from ariadne_nav.eval.step5_recent import Recorder, loop_flags
from ariadne_nav.rl.settings import load_rl_config

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "step5_shield"
CONFIG = "ppo_split"


class TimeShield:
    """늦는 후보를 마스크에서 뺀 뒤 안의 에이전트(PPO)에게 고르게 한다."""

    def __init__(self, inner, cfg: dict[str, Any]):
        self.inner = inner
        self.timer = ChainSurvival(cfg, lookahead=False)
        self.changed = 0
        self.decisions = 0

    def begin(self, key: int) -> None:
        if hasattr(self.inner, "begin"):
            self.inner.begin(key)

    def mask(self, info: dict[str, Any]) -> np.ndarray:
        s = self.timer.scores(info)
        allowed, arrive, left = s["allowed"], s["arrive"], s["left"]
        late = ~np.isfinite(arrive) | (arrive + left > info["view"].deadline_ticks)
        mask = np.array(info["action_mask"], dtype=bool).copy()
        if late.all():
            keep = int(allowed[np.nan_to_num(arrive + left, nan=np.inf, posinf=1e18).argmin()])
            mask[:] = False
            mask[keep] = True
        else:
            mask[allowed[late]] = False
        return mask

    def act(self, obs: dict[str, np.ndarray], info: dict[str, Any]) -> int:
        mask = self.mask(info)
        self.decisions += 1
        if not np.array_equal(mask, np.asarray(info["action_mask"], dtype=bool)):
            self.changed += 1
        shielded = dict(info)
        shielded["action_mask"] = mask
        shielded.pop("policy_mask", None)
        return self.inner.act(obs, shielded)


def method_name(seed: int, shield: bool) -> str:
    return f"ppo@B3m_s{seed}_{'shield' if shield else 'plain'}"


def _episode(task: tuple) -> dict[str, Any]:
    method, scenario, seed, verdict, overrides = task
    shield = method.endswith("_shield")
    cfg = load_config(scenario, overrides)
    inner = TimeShield(step5_diag._AGENT, cfg) if shield else step5_diag._AGENT
    agent = Recorder(inner)
    started = time.perf_counter()
    episode, env, _ = play(scenario, "ppo", seed, overrides, agent=agent, world_factory=_factory(verdict))
    flags = loop_flags(agent.history)
    return {
        "method": method, "scenario": scenario, "seed": seed, "outcome": episode.outcome.name, "ticks": episode.ticks,
        "hp": round(episode.hp, 2), "decisions": episode.decisions, "killer": episode.killer or "",
        "loop_decisions": int(sum(flags)), "loop_share": round(sum(flags) / max(len(flags), 1), 4),
        "shield_changed": inner.changed if shield else 0, "seconds": round(time.perf_counter() - started, 2),
    }


def cmd_eval(workers: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "val_episodes.csv"
    done = Counter(r["method"] for r in read_rows(path))
    cfg = load_rl_config(CONFIG)
    base = boards(cfg, role="validation")
    for s in SEEDS:
        model = final_path(s)
        for shield in (True, False):
            method = method_name(s, shield)
            if done.get(method, 0) == len(base):
                continue
            if done.get(method, 0):
                raise ValueError(f"{method}: 일부만 기록돼 있습니다. 그 줄을 지우고 다시 돌리세요")
            started = time.perf_counter()
            rows = run_pool([(method, sc, seed, v, cfg["overrides"]) for sc, seed, v in base], _episode, model, workers)
            for row in rows:
                row.update(model=str(model), seed_run=s, boards="validation")
            write_rows(path, rows, append=True)
            c = Counter(kind(r["outcome"]) for r in rows)
            print(f"{method}: 성공 {c['성공']} 사망 {c['사망']} 시간 초과 {c['시간 초과']} ({time.perf_counter() - started:.0f}초)", flush=True)
    cmd_summary()


def cmd_summary() -> None:
    rows = read_rows(OUT / "val_episodes.csv")
    greedy = _by(read_rows(VAL_GREEDY), "greedy")
    new = {s: _by(rows, method_name(s, True)) for s in SEEDS}
    old = {s: _by(rows, method_name(s, False)) for s in SEEDS}
    lines = ["# Step 5 시간 실드 (11/30, 300만 PPO + 늦는 후보 제외, 혼합 검증 판 300판, 결정적)", ""]
    ready = [s for s in SEEDS if len(new[s]) == len(greedy) and len(old[s]) == len(greedy)]
    lines += ["## 실드 있음 대 실드 없음 (같은 300만 PPO)", HEAD]
    per_seed = {s: pair(new[s], old[s]) for s in ready}
    for s in ready:
        lines.append(_line(f"시드 {s}: 실드 없음 → 있음", per_seed[s]))
    verdict: dict[str, Any] = {"끝난 시드": ready}
    if len(ready) == len(SEEDS):
        total = _sum(list(per_seed.values()))
        d, lo, hi = _boot(new, old)
        lines.append(_line("세 시드 합", total) + f" 지도별 재표집 {d:+.1%} [{lo:+.1%}, {hi:+.1%}]")
        verdict.update(judge(per_seed, total))
        verdict["세 시드 합"] = {**total, "지도별 재표집": [d, lo, hi]}
        lines.append(f"\n**판정 (PROGRESS.md 11/30 규칙): {verdict['판정']}** (시드별 만족 {verdict['시드별 만족']})")
        lines += ["", "시나리오별 (세 시드 합, 판정에 안 씀):", HEAD]
        for sc in SCENARIOS:
            sts = [pair({k: x for k, x in new[s].items() if k[0] == sc}, {k: x for k, x in old[s].items() if k[0] == sc}) for s in SEEDS]
            lines.append(_line(NAMES[sc], _sum(sts)))
        lines += ["", "Greedy와 (판정에 안 씀):", HEAD]
        vs_g = {s: pair(new[s], greedy) for s in SEEDS}
        d, lo, hi = _boot(new, {s: greedy for s in SEEDS})
        lines.append(_line("세 시드 합: Greedy → 실드 PPO", _sum(list(vs_g.values()))) + f" 지도별 재표집 {d:+.1%} [{lo:+.1%}, {hi:+.1%}]")
        verdict["Greedy 대비 합"] = {**_sum(list(vs_g.values())), "지도별 재표집": [d, lo, hi]}
    else:
        lines.append(f"\n세 시드가 다 평가되지 않았다 (끝난 시드 {ready}). 판정이 아니다.")
    sh = [r for r in rows if r["method"].endswith("_shield")]
    if sh:
        ch = sum(int(r["shield_changed"]) for r in sh)
        dec = sum(int(r["decisions"]) for r in sh)
        lines.append(f"\n실드가 마스크를 바꾼 판단: {ch}/{dec} ({ch / max(dec, 1):.1%})")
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
