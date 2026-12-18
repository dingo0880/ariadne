"""체력 감소 뒤 반복 개입 진단 (11/26 사용자 지시). B, 혼합 검증 판 300판, 재학습 없음, 탐색용.

개입 조건 (공개 관측만): 관측 벡터의 체력 값(vector[0] = 체력 / 최대 체력)이 직전 판단 때보다 줄었으면 개입한다.
개입 내용: 미리 정한 '길 위험 합 최소' 규칙 (같으면 목표 쪽 전진이 큰 것, 그다음 번호). 관측 cand 열만 쓴다.
개입하지 않는 판단은 B(그 시드의 final.zip)가 결정적으로 고른다. 위험 종류는 보지 않는다.

기존 B 결과(11/25 시드 비교 기록)와 판마다 짝짓는다. B와 다른 후보를 실제로 고른 적이 없는 판은 기존 결과와
끝·틱이 같아야 한다. 규칙과 판정은 PROGRESS.md 11/26에 먼저 적었다. 규칙을 섞은 변형이라 채택 후보가 아니다.

  python scripts/hp_drop_intervene.py run [--workers 15]
  python scripts/hp_drop_intervene.py summary
결과: outputs/step5_hp_drop/
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import first_damage_check as fd  # noqa: E402

from ariadne_nav.eval.report import Paired  # noqa: E402
from ariadne_nav.eval.runner import play  # noqa: E402
from ariadne_nav.eval.step5_diag import _factory, boards, read_rows, write_rows  # noqa: E402
from ariadne_nav.eval.step5_recent import loop_flags  # noqa: E402
from ariadne_nav.rl.settings import load_rl_config  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "step5_hp_drop"
RECORDS = ROOT / "outputs" / "step5_seeds" / "val_episodes.csv"
CONFIG = "ppo_path_risk"
SEEDS = (0, 1, 2)
SCENARIOS = ("retreat", "radiation", "cqb")
NAMES = {"retreat": "후퇴/전진", "radiation": "방사능", "cqb": "CQB"}
HP = 0  # 관측 벡터에서 체력 / 최대 체력의 자리 (env/observation.py)


class HpDropAgent:
    """B를 그대로 쓰되, 관측 체력이 직전 판단보다 줄었으면 길 위험 합 최소 후보를 고른다."""

    def __init__(self, inner):
        self.inner = inner
        self.last_hp: float | None = None
        self.triggers = 0  # 개입 조건이 맞은 판단 수
        self.overrides = 0  # 그중 B와 다른 후보를 고른 판단 수
        self.first_trigger_t: int | None = None
        self.history: list[tuple[int, tuple[int, int], float]] = []

    def act(self, obs: dict[str, np.ndarray], info: dict[str, Any]) -> int:
        pos = (int(info["view"].pos[0]), int(info["view"].pos[1]))
        self.history.append((int(info["t"]), pos, float(info["to_goal"][pos])))
        b = int(self.inner.act(obs, info))
        hp = float(obs["vector"][HP])
        drop = self.last_hp is not None and hp < self.last_hp
        self.last_hp = hp
        if not drop:
            return b
        self.triggers += 1
        if self.first_trigger_t is None:
            self.first_trigger_t = int(info["t"])
        cand = obs["cand"]
        feats = {"path_sum": np.array([fd._path_sum(float(x)) for x in cand[:, fd.COLS["path_sum"]]]),
                 "progress": cand[:, fd.COLS["progress"]].astype(np.float64)}
        r = fd.rule_choice(feats, np.asarray(info["action_mask"], dtype=bool))
        self.overrides += int(r != b)
        return r


def run_board(task: tuple) -> dict[str, Any]:
    seed, scenario, board, verdict, overrides = task
    started = time.perf_counter()
    agent = HpDropAgent(fd._agent(seed))
    episode, env, _ = play(scenario, "ppo", board, overrides, agent=agent, world_factory=_factory(verdict))
    flags = loop_flags(agent.history)
    return {
        "seed": seed, "scenario": scenario, "board": board, "outcome": episode.outcome.name, "ticks": episode.ticks,
        "hp": round(episode.hp, 3), "decisions": episode.decisions, "triggers": agent.triggers,
        "overrides": agent.overrides, "first_trigger_t": "" if agent.first_trigger_t is None else agent.first_trigger_t,
        "loop_share": round(sum(flags) / max(len(flags), 1), 4), "seconds": round(time.perf_counter() - started, 1),
    }


def _old() -> dict[tuple[int, str, int], dict[str, str]]:
    out = {}
    for r in read_rows(RECORDS):
        for s in SEEDS:
            if r["method"] == f"ppo@B_s{s}_det":
                out[(s, r["scenario"], int(r["seed"]))] = r
    return out


def cmd_run(workers: int) -> None:
    cfg = load_rl_config(CONFIG)
    base = boards(cfg, role="validation")
    tasks = [(s, sc, b, v, cfg["overrides"]) for s in SEEDS for sc, b, v in base]
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, row in enumerate(pool.map(run_board, tasks, chunksize=1), 1):
            rows.append(row)
            if i % 100 == 0 or i == len(tasks):
                print(f"{i}/{len(tasks)}판, {(time.perf_counter() - started) / 60:.1f}분", flush=True)
    old = _old()
    bad = []
    for r in rows:
        o = old[(r["seed"], r["scenario"], r["board"])]
        r["B_outcome"], r["B_ticks"], r["B_loop_share"] = o["outcome"], int(o["ticks"]), float(o["loop_share"])
        r["same_as_B"] = (r["outcome"], r["ticks"]) == (o["outcome"], int(o["ticks"]))
        if r["overrides"] == 0 and not r["same_as_B"]:
            bad.append((r["seed"], r["scenario"], r["board"]))
    write_rows(OUT / "episodes.csv", rows)
    print(f"B와 다른 후보를 고른 적이 없는데 기존 결과와 다른 판: {bad}")
    if bad:
        raise SystemExit("확인 실패. 멈추고 확인합니다")
    cmd_summary()


def _is(outcome: str, kind: str) -> bool:
    if kind == "success":
        return outcome == "SUCCESS"
    if kind == "death":
        return outcome.startswith("DEAD")
    return outcome == "TIMEOUT"


def _stats(rows: list[dict[str, str]]) -> dict[str, Any]:
    gained = sum(_is(r["outcome"], "success") and not _is(r["B_outcome"], "success") for r in rows)
    lost = sum(_is(r["B_outcome"], "success") and not _is(r["outcome"], "success") for r in rows)
    out: dict[str, Any] = {"boards": len(rows), "gained": gained, "lost": lost, "net": gained - lost}
    for kind in ("success", "death", "timeout"):
        out[f"B_{kind}"] = sum(_is(r["B_outcome"], kind) for r in rows)
        out[f"V_{kind}"] = sum(_is(r["outcome"], kind) for r in rows)
        out[f"d_{kind}"] = out[f"V_{kind}"] - out[f"B_{kind}"]
    out["triggered_boards"] = sum(int(r["triggers"]) > 0 for r in rows)
    out["overridden_boards"] = sum(int(r["overrides"]) > 0 for r in rows)
    out["overrides"] = sum(int(r["overrides"]) for r in rows)
    # 원래 사망한 판이 어디로 갔나, 원래 성공한 판이 어디로 갔나
    out["B_death_to"] = dict(Counter(r["outcome"] for r in rows if _is(r["B_outcome"], "death")))
    out["B_success_to"] = dict(Counter(r["outcome"] for r in rows if _is(r["B_outcome"], "success")))
    p = Paired(gained, lost, len(rows)) if rows else None
    if p:
        lo, hi = p.interval
        out["paired"] = f"{p.difference:+.1%} [{lo:+.1%}, {hi:+.1%}] p={p.p_value:.3f}"
    out["loop_B"] = round(float(np.mean([float(r["B_loop_share"]) for r in rows])), 4) if rows else ""
    out["loop_V"] = round(float(np.mean([float(r["loop_share"]) for r in rows])), 4) if rows else ""
    return out


def _line(name: str, s: dict[str, Any]) -> str:
    return (f"| {name} | {s['gained']} | {s['lost']} | {s['net']:+d} | {s['B_success']} → {s['V_success']} | "
            f"{s['B_death']} → {s['V_death']} ({s['d_death']:+d}) | {s['B_timeout']} → {s['V_timeout']} ({s['d_timeout']:+d}) | "
            f"{s['triggered_boards']} / {s['overridden_boards']} |")


def cmd_summary() -> None:
    rows = read_rows(OUT / "episodes.csv")
    for r in rows:
        r["seed"] = int(r["seed"])
    head = ("| 묶음 | 얻은 성공 | 잃은 성공 | 순이득 | 성공 B → 개입 | 사망 B → 개입 | 시간 초과 B → 개입 | 개입한 판 / B와 다르게 고른 판 |\n"
            "|---|---|---|---|---|---|---|---|")
    lines = [f"체력 감소 뒤 반복 개입 (길 위험 합 최소), 혼합 검증 판 {len(rows) // len(SEEDS)}판 × 시드 {len(SEEDS)}. 탐색용이다.",
             "\n## 시드별 (세 시나리오 합)", head]
    verdict: dict[str, Any] = {}
    ok = 0
    for s in SEEDS:
        st = _stats([r for r in rows if r["seed"] == s])
        lines.append(_line(f"시드 {s}", st))
        good = st["net"] > 0 and st["V_death"] <= st["B_death"]
        ok += good
        verdict[f"시드 {s}"] = {**st, "순이득 > 0이고 사망 ≤ B": good}
    total = _stats(rows)
    lines.append(_line("세 시드 합", total))
    verdict["세 시드 합"] = total
    lines.append("\n성공 짝 비교 (개입 − B, 판정에 안 씀): " + "; ".join(
        f"시드 {s} {verdict[f'시드 {s}']['paired']}" for s in SEEDS) + f"; 합 {total['paired']}")
    lines.append("맴돌기 판단 비율 B → 개입: " + "; ".join(
        f"시드 {s} {verdict[f'시드 {s}']['loop_B']:.1%} → {verdict[f'시드 {s}']['loop_V']:.1%}" for s in SEEDS))
    lines.append("\n## 시나리오별 (세 시드 합)")
    lines.append(head)
    for sc in SCENARIOS:
        st = _stats([r for r in rows if r["scenario"] == sc])
        lines.append(_line(NAMES[sc], st))
        verdict[NAMES[sc]] = st
    lines.append("\n## 시나리오 × 시드")
    lines.append(head)
    for sc in SCENARIOS:
        for s in SEEDS:
            st = _stats([r for r in rows if r["scenario"] == sc and r["seed"] == s])
            lines.append(_line(f"{NAMES[sc]} 시드 {s}", st))
    lines.append("\n## 원래 끝이 어디로 갔나 (세 시드 합)")
    lines.append(f"- B 사망 판 → {total['B_death_to']}")
    lines.append(f"- B 성공 판 → {total['B_success_to']}")
    total_net = total["net"]
    if ok >= 2:
        text = "여러 시드에서 얻은 성공이 잃은 성공보다 많고 사망도 늘지 않았다. 공통 위험 특징을 학습에 더 잘 쓰는 실험을 검토할 근거가 된다"
    elif ok == 0 or total_net <= 0:
        text = "순이득이 없다. 이 규칙을 반복 적용하는 방향은 여기서 마무리한다"
    else:
        text = "한 시드에서만 순이득이 있다. 근거가 약하다"
    verdict["조건을 만족한 시드 수"] = ok
    verdict["판정"] = text
    lines.append(f"\n## 판정 (PROGRESS.md 11/26 규칙): {text} (만족한 시드 {ok}/3, 세 시드 합 순이득 {total_net:+d})")
    out = "\n".join(lines)
    print(out)
    (OUT / "summary.txt").write_text(out + "\n", encoding="utf-8")
    (OUT / "verdict.json").write_text(json.dumps(verdict, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=("run", "summary"))
    parser.add_argument("--workers", type=int, default=15)
    args = parser.parse_args()
    if args.cmd == "run":
        cmd_run(args.workers)
    else:
        cmd_summary()


if __name__ == "__main__":
    main()
