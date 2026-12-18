"""배그 재현 판 목표형 평가 (11/29 사용자 결정, CLAUDE.md 7장). 학습은 없다.

평가용 경기(경기 단위 50/50으로 나눈 절반)로 만든 판에서, 학습 시나리오로만 학습한 모델과 규칙을 잰다.
판정 규칙은 PROGRESS.md 11/29 "배그 목표형 평가 계획"에 판을 열기 전에 적었다.

- 판: 950000~950199 (`seeds.PUBG_EVAL_SEEDS`). 시드가 평가용 경기와 그 경기의 착지 지점을 고른다.
- 사망 확률·위협 시간은 보정용 경기(개발 시드 0~199)에서 무작위 생존 54.0%로 맞췄다. 평가용 결과를 보고 고치지 않는다.
- 방법: 무작위, Greedy, d1, v4, 300만 B 시드 0·1·2 (순수 PPO, 섞기 Greedy·d1·v4). 결정적.
- 주 비교 두 개 (둘 다 보고): 순수 300만 PPO − Greedy, 섞기(Greedy) − Greedy. 분류는 기존 `classify`와 같다.

실행 (PC):
  python -m ariadne_nav.eval.step5_pubg eval
  python -m ariadne_nav.eval.step5_pubg summary
결과: outputs/step5_pubg/
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any

from ariadne_nav.config import load_config
from ariadne_nav.eval import step5_diag
from ariadne_nav.eval.runner import make_agent, play
from ariadne_nav.eval.seeds import PUBG_EVAL_SEEDS
from ariadne_nav.eval.step5_diag import read_rows, run_pool, write_rows
from ariadne_nav.eval.step5_hybrid import Hybrid
from ariadne_nav.eval.step5_hybrid_confirm import SEEDS, Track, _fmt, compare, ppo_name, single
from ariadne_nav.eval.step5_hybrid_ext import FALLBACKS, RULE, SHORT, hyb_name
from ariadne_nav.eval.step5_long import final_path, kind
from ariadne_nav.eval.step5_recent import loop_flags
from ariadne_nav.rl.settings import load_rl_config

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "step5_pubg"
SMOKE_OUT = ROOT / "outputs" / "step5_pubg_smoke"
SCENARIO = "pubg_goal"
CONFIG = "ppo_path_risk"  # B와 같은 관측 설정


def overrides(split: str = "evaluation") -> dict[str, Any]:
    return {**load_rl_config(CONFIG)["overrides"], "pubg": {"split": split}}


def methods() -> list[tuple[str, Path | None, str | None]]:
    out: list[tuple[str, Path | None, str | None]] = [("random", None, None)] + [(m, None, None) for m in FALLBACKS]
    for s in SEEDS:
        out.append((ppo_name(s), final_path(s), None))
        out += [(hyb_name(s, f), final_path(s), f) for f in FALLBACKS]
    return out


def _episode(task: tuple) -> dict[str, Any]:
    method, seed, ov, fallback = task
    cfg = load_config(SCENARIO, ov)
    if method == "random" or method in FALLBACKS:
        agent, name = Track(make_agent(method, cfg, seed)), method
    elif fallback is None:
        agent, name = Track(step5_diag._AGENT), "ppo"
    else:
        agent, name = Hybrid(step5_diag._AGENT, make_agent(fallback, cfg, seed), RULE), "ppo"
    started = time.perf_counter()
    try:
        episode, env, _ = play(SCENARIO, name, seed, ov, agent=agent)
    except RuntimeError:  # 신이 살 수 있는 착지 지점이 없는 판
        return {"method": method, "fallback": fallback or "", "scenario": SCENARIO, "seed": seed, "outcome": "NO_BOARD",
                "ticks": 0, "hp": 0, "decisions": 0, "killer": "", "match_id": "", "t0_s": "", "max_ticks": 0,
                "loop_decisions": 0, "loop_share": 0.0, "switched": False, "switch_reason": "", "seconds": 0.0}
    flags = loop_flags(agent.history)
    sw = agent.switched
    world = env.world
    return {
        "method": method, "fallback": fallback or "", "scenario": SCENARIO, "seed": seed, "outcome": episode.outcome.name,
        "ticks": episode.ticks, "hp": round(episode.hp, 2), "decisions": episode.decisions, "killer": episode.killer or "",
        "match_id": world.match_id, "t0_s": world.t0_s, "max_ticks": world.max_ticks,
        "loop_decisions": int(sum(flags)), "loop_share": round(sum(flags) / max(len(flags), 1), 4),
        "switched": sw is not None, "switch_reason": sw[2] if sw else "",
        "seconds": round(time.perf_counter() - started, 2),
    }


def cmd_eval(workers: int, smoke: bool) -> None:
    out = SMOKE_OUT if smoke else OUT
    out.mkdir(parents=True, exist_ok=True)
    path = out / "episodes.csv"
    done = Counter(r["method"] for r in read_rows(path))
    # 점검은 개발 시드(보정용 경기)로 돈다. 평가용 판을 미리 보지 않는다
    seeds = [0, 1, 2] if smoke else list(PUBG_EVAL_SEEDS)
    ov = overrides("calibration" if smoke else "evaluation")
    for method, model, fallback in methods():
        if model is not None and not model.exists():
            raise SystemExit(f"{method}: 저장본이 없습니다 ({model})")
        if done.get(method, 0) == len(seeds):
            continue
        if done.get(method, 0):
            raise ValueError(f"{method}: 일부만 기록돼 있습니다. 그 줄을 지우고 다시 돌리세요")
        started = time.perf_counter()
        rows = run_pool([(method, s, ov, fallback) for s in seeds], _episode, model, workers)
        for r in rows:
            r.update(model=str(model or ""), boards="smoke" if smoke else "950000")
        write_rows(path, rows, append=True)
        c = Counter(kind(r["outcome"]) if r["outcome"] != "NO_BOARD" else "판 없음" for r in rows)
        print(f"{method}: {dict(c)} ({time.perf_counter() - started:.0f}초)", flush=True)
    cmd_summary(smoke)


def cmd_summary(smoke: bool = False) -> None:
    out = SMOKE_OUT if smoke else OUT
    rows = [r for r in read_rows(out / "episodes.csv") if r["outcome"] != "NO_BOARD"]
    have = Counter(r["method"] for r in read_rows(out / "episodes.csv"))
    lines = ["# 배그 재현 판 목표형 평가 (11/29, 950000~950199, 평가용 경기, 결정적)", ""]
    if len({have.get(m, 0) for m, _, _ in methods()}) != 1:
        lines.append(f"아직 다 돌지 않았다 ({dict(have)})")
        text = "\n".join(lines)
        print(text)
        (out / "summary.md").write_text(text + "\n", encoding="utf-8")
        return
    sc = (SCENARIO,)
    boards = len({r["seed"] for r in rows if r["method"] == "greedy"})
    no_board = sum(1 for r in read_rows(out / "episodes.csv") if r["method"] == "greedy" and r["outcome"] == "NO_BOARD")
    matches = len({r["match_id"] for r in rows if r["method"] == "greedy"})
    lines.append(f"판 {boards}개 (경기 {matches}개), 신이 살 수 있는 착지 지점이 없어 못 만든 판 {no_board}개")
    verdict: dict[str, Any] = {"boards": boards, "matches": matches, "no_board": no_board}
    g = lambda s: "greedy"  # noqa: E731
    main = {"순수 300만 PPO 대 Greedy": compare(rows, sc, ppo_name, g),
            "섞기(Greedy) 대 Greedy": compare(rows, sc, lambda s: hyb_name(s, "greedy"), g)}
    verdict["주 비교"] = {k: v["분류"] for k, v in main.items()}
    lines.append("\n## 주 비교 (둘 다 보고)")
    for k, v in main.items():
        lines.append(f"- **{k}: {v['분류']}**")
    for k, v in main.items():
        lines += _fmt(k, v)
    lines.append("\n## 함께 보고 (판정에 안 씀)")
    for m in ("random", "chain_d1", "escape_v4"):
        st = single(rows, sc, m, "greedy")
        verdict[f"{m} 대 Greedy"] = st
        lines.append(f"- {m} 대 Greedy: 성공 {st['old_성공']} → {st['new_성공']}, 사망 {st['old_사망']} → {st['new_사망']}, "
                     f"시간 초과 {st['old_시간 초과']} → {st['new_시간 초과']}, {st['짝 비교']}")
    for f in ("chain_d1", "escape_v4"):
        key = f"섞기({SHORT[f]}) 대 {FALLBACKS[f]}"
        main[key] = compare(rows, sc, lambda s, f=f: hyb_name(s, f), lambda s, f=f: f, FALLBACKS[f])
        lines += _fmt(key, main[key])
    verdict["비교"] = main
    text = "\n".join(lines)
    print(text)
    (out / "summary.md").write_text(text + "\n", encoding="utf-8")
    (out / "verdict.json").write_text(json.dumps(verdict, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


# --- 넘기기 학습 M (11/29 사용자 요청, 규칙은 PROGRESS.md 11/29 "배그 판 M 평가 계획"에 먼저 적음) ---
RUNS = ROOT / "outputs" / "rl"
M_FILE = "m_episodes.csv"


def m_name(s: int) -> str:
    return f"ppo@M_s{s}_det"


def b40_name(s: int) -> str:
    return f"ppo@B40_s{s}_det"


def m_methods() -> list[tuple[str, Path, str]]:
    """(이름, 저장본, 관측·행동 설정). 40만 B는 M과 학습 길이가 같은 짝이다."""
    out = []
    for s in SEEDS:
        out.append((b40_name(s), RUNS / f"split_B_separate_seed{s}" / "final.zip", "ppo_path_risk"))
        out.append((m_name(s), RUNS / f"split_M_seed{s}" / "final.zip", "ppo_split_delegate"))
    return out


def _m_overrides(config: str, split: str) -> dict[str, Any]:
    return {**load_rl_config(config)["overrides"], "pubg": {"split": split}}


def _episode_m(task: tuple) -> dict[str, Any]:
    from ariadne_nav.eval.step5_delegate import Counting

    method, seed, ov = task
    rules = list(ov.get("action", {}).get("delegate", []))
    agent = Counting(step5_diag._AGENT, rules)
    started = time.perf_counter()
    try:
        episode, env, _ = play(SCENARIO, "ppo", seed, ov, agent=agent)
    except RuntimeError:
        return {"method": method, "scenario": SCENARIO, "seed": seed, "outcome": "NO_BOARD", "ticks": 0, "hp": 0,
                "decisions": 0, "killer": "", "match_id": "", "loop_decisions": 0, "loop_share": 0.0,
                **{f"delegated_{r}": 0 for r in DELEGATES}, "policy_decisions": 0, "seconds": 0.0}
    flags = loop_flags(agent.history)
    return {
        "method": method, "scenario": SCENARIO, "seed": seed, "outcome": episode.outcome.name, "ticks": episode.ticks,
        "hp": round(episode.hp, 2), "decisions": episode.decisions, "killer": episode.killer or "",
        "match_id": env.world.match_id, "loop_decisions": int(sum(flags)), "loop_share": round(sum(flags) / max(len(flags), 1), 4),
        **{f"delegated_{r}": agent.delegated[r] for r in DELEGATES}, "policy_decisions": len(agent.history),
        "seconds": round(time.perf_counter() - started, 2),
    }


DELEGATES = ("greedy", "chain_d1", "escape_v4")


def cmd_eval_m(workers: int, smoke: bool) -> None:
    out = SMOKE_OUT if smoke else OUT
    out.mkdir(parents=True, exist_ok=True)
    path = out / M_FILE
    done = Counter(r["method"] for r in read_rows(path))
    seeds = [0, 1, 2] if smoke else list(PUBG_EVAL_SEEDS)
    split = "calibration" if smoke else "evaluation"
    for method, model, config in m_methods():
        run = model.parent / "run.json"
        if not model.exists() or json.loads(run.read_text(encoding="utf-8")).get("status") != "complete":
            if smoke:
                print(f"{method}: 학습이 끝나지 않아 점검에서 건너뜀", flush=True)
                continue
            raise SystemExit(f"{method}: 학습이 끝나지 않았습니다 ({model.parent})")
        if done.get(method, 0) == len(seeds):
            continue
        if done.get(method, 0):
            raise ValueError(f"{method}: 일부만 기록돼 있습니다. 그 줄을 지우고 다시 돌리세요")
        started = time.perf_counter()
        rows = run_pool([(method, s, _m_overrides(config, split)) for s in seeds], _episode_m, model, workers)
        for r in rows:
            r.update(model=str(model), boards="smoke" if smoke else "950000")
        write_rows(path, rows, append=True)
        c = Counter(kind(r["outcome"]) if r["outcome"] != "NO_BOARD" else "판 없음" for r in rows)
        share = sum(int(r[f"delegated_{d}"]) for r in rows for d in DELEGATES) / max(sum(int(r["policy_decisions"]) for r in rows), 1)
        print(f"{method}: {dict(c)}, 맡긴 판단 {share:.1%} ({time.perf_counter() - started:.0f}초)", flush=True)
    cmd_summary_m(smoke)


def cmd_summary_m(smoke: bool = False) -> None:
    out = SMOKE_OUT if smoke else OUT
    m_rows = read_rows(out / M_FILE)
    have = Counter(r["method"] for r in m_rows)
    lines = ["# 배그 재현 판 목표형: 넘기기 학습 M (11/29, 950000~950199, 결정적)", ""]
    if len({have.get(m, 0) for m, _, _ in m_methods()}) != 1 or not have:
        lines.append(f"아직 다 돌지 않았다 ({dict(have)})")
        text = "\n".join(lines)
        print(text)
        (out / "summary_m.md").write_text(text + "\n", encoding="utf-8")
        return
    rows = [r for r in read_rows(out / "episodes.csv") + m_rows if r["outcome"] != "NO_BOARD"]
    sc = (SCENARIO,)
    g = lambda s: "greedy"  # noqa: E731
    main = {"M 대 Greedy": compare(rows, sc, m_name, g)}
    verdict: dict[str, Any] = {"주 비교": {k: v["분류"] for k, v in main.items()}}
    lines.append(f"- **M 대 Greedy: {main['M 대 Greedy']['분류']}**")
    lines += _fmt("M 대 Greedy", main["M 대 Greedy"])
    lines.append("\n## 함께 보고 (판정에 안 씀)")
    more = {"M 대 40만 B": compare(rows, sc, m_name, b40_name, "40만 B"),
            "40만 B 대 Greedy": compare(rows, sc, b40_name, g),
            "M 대 순수 300만 PPO": compare(rows, sc, m_name, ppo_name, "300만 PPO")}
    for k, v in more.items():
        lines += _fmt(k, v)
    share = {}
    for s in SEEDS:
        mine = [r for r in m_rows if r["method"] == m_name(s) and r["outcome"] != "NO_BOARD"]
        total = max(sum(int(r["policy_decisions"]) for r in mine), 1)
        share[s] = {d: sum(int(r[f"delegated_{d}"]) for r in mine) / total for d in DELEGATES}
    lines.append("\n맡긴 판단 비율 (정책 판단 중): " + "; ".join(
        f"시드 {s} " + ", ".join(f"{d} {v:.1%}" for d, v in share[s].items()) for s in SEEDS))
    verdict.update({"비교": {**main, **more}, "맡긴 판단 비율": share})
    text = "\n".join(lines)
    print(text)
    (out / "summary_m.md").write_text(text + "\n", encoding="utf-8")
    (out / "verdict_m.json").write_text(json.dumps(verdict, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=("eval", "summary", "eval-m", "summary-m"))
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--smoke", action="store_true", help="개발 시드 3판으로 코드만 점검한다 (결과로 쓰지 않는다)")
    args = parser.parse_args()
    if args.cmd == "eval":
        cmd_eval(args.workers, args.smoke)
    elif args.cmd == "summary":
        cmd_summary(args.smoke)
    elif args.cmd == "eval-m":
        cmd_eval_m(args.workers, args.smoke)
    else:
        cmd_summary_m(args.smoke)


if __name__ == "__main__":
    main()
