"""갈림 진단 (11/26 사용자 지시). 방사능 검증 판, 재학습 없음, 탐색용.

B가 시간 초과한 판 중에서 D(시간 초과 −10)와 Greedy의 결과가 반대인 판을 본다. 판은 11/25 시드 비교 기록에서 고른다.
  실패 묶음: B 시간 초과 · D 사망 · Greedy 성공 (5판)
  대조 묶음: B 시간 초과 · D 성공 · Greedy 사망 (13판)
판마다 D(그 시드의 final.zip, 결정적)와 Greedy를 같은 환경 설정으로 다시 돌린다 (끝·틱이 기존 기록과 같아야 한다).
규칙과 정의는 PROGRESS.md 11/26에 먼저 적었다.

- 이동이 갈린 틱 T: 두 정책의 칸이 처음 다른 틱.
- 갈린 판단: 각 정책이 T 전에 마지막으로 내린 판단.
- 같은 관측: (1) T 전까지 매 틱 공개 정보 지문이 같은가 (2) 갈린 판단이 같은 틱이면 정책 입력 전체가 같은가.
- 고른 후보의 공개 위험 추정치: 관측 cand 열(칸 위험, 길 위험 합·최대). 길 위험 합은 변환 전 값으로 되돌린다.
- 실제 누적 피폭: T 뒤 실제로 받은 피해 (위험별). 모르고 받은 피폭 = 들어가기 직전 공개 추정 피해가 0이던 틱의 피해.
숨은 정보(실제 농도)는 사후 분석에만 쓴다.

  python scripts/divergence_check.py run [--workers 9]
  python scripts/divergence_check.py summary
결과: outputs/step5_divergence/
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from ariadne_nav.config import load_config
from ariadne_nav.env.ariadne_env import AriadneEnv
from ariadne_nav.eval.runner import make_agent
from ariadne_nav.eval.step5_diag import _factory, boards, read_rows, write_rows
from ariadne_nav.hazards.layers import FieldLayer
from ariadne_nav.hazards.model import Damage
from ariadne_nav.rl.settings import load_rl_config

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "step5_divergence"
RUNS = ROOT / "outputs" / "rl"
SCENARIO = "radiation"
SEEDS = (0, 1, 2)
CONFIG_D = "ppo_split_timeout"  # D의 학습 설정. 관측·환경은 ppo_path_risk와 같고 보상만 다르다
CONFIG_G = "ppo_path_risk"  # Greedy를 평가한 설정 (11/12 step5_split)
RECORDS = ROOT / "outputs" / "step5_reward_seeds" / "episodes.csv"
GREEDY_RECORDS = ROOT / "outputs" / "step5_split" / "val_episodes.csv"
WINDOWS = (8, 16, 32, 64)
GROUP_NAMES = {"fail": "실패 (D 사망·Greedy 성공)", "contrast": "대조 (D 성공·Greedy 사망)"}
# 미리 적은 판 (PROGRESS.md 11/26). 기록에서 다시 골라 같은지 확인한다.
EXPECTED = {
    "fail": [(1, 2000029), (1, 2000096), (2, 2000060), (2, 2000074), (2, 2000090)],
    "contrast": [(0, 2000016), (0, 2000076), (1, 2000012), (1, 2000022), (1, 2000024), (1, 2000040), (1, 2000045),
                 (1, 2000046), (1, 2000053), (1, 2000093), (2, 2000012), (2, 2000013), (2, 2000068)],
}
COL_CELL, COL_PROGRESS, COL_TRAVEL, COL_PATH_SUM, COL_PATH_MAX = 5, 3, 4, 10, 11
EPS = 1e-6

_MODELS: dict[int, Any] = {}


# 판 고르기 ------------------------------------------------------------------------------


def select_cases() -> dict[str, list[tuple[int, int]]]:
    rows = read_rows(RECORDS)
    greedy = {int(r["seed"]): r["outcome"] for r in read_rows(GREEDY_RECORDS)
              if r["method"] == "greedy" and r["scenario"] == SCENARIO}
    out: dict[str, list[tuple[int, int]]] = {"fail": [], "contrast": []}
    for s in SEEDS:
        b = {int(r["seed"]): r["outcome"] for r in rows if r["method"] == f"ppo@B_s{s}_끝_det" and r["scenario"] == SCENARIO}
        d = {int(r["seed"]): r["outcome"] for r in rows if r["method"] == f"ppo@D_s{s}_끝_det" and r["scenario"] == SCENARIO}
        for board in sorted(b):
            if b[board] != "TIMEOUT":
                continue
            if d[board] == "DEAD_HAZARD" and greedy[board] == "SUCCESS":
                out["fail"].append((s, board))
            elif d[board] == "SUCCESS" and greedy[board] == "DEAD_HAZARD":
                out["contrast"].append((s, board))
    return out


def old_results() -> dict[tuple[str, int, int], tuple[str, int]]:
    """(정책, D 시드, 판) → (끝, 틱). Greedy는 시드와 무관하다."""
    out = {}
    for r in read_rows(RECORDS):
        if r["scenario"] != SCENARIO or not r["method"].endswith("_끝_det"):
            continue
        arm, seed = r["method"].split("@")[1].split("_")[:2]
        out[(arm, int(seed[1:]), int(r["seed"]))] = (r["outcome"], int(r["ticks"]))
    for r in read_rows(GREEDY_RECORDS):
        if r["method"] == "greedy" and r["scenario"] == SCENARIO:
            for s in SEEDS:
                out[("G", s, int(r["seed"]))] = (r["outcome"], int(r["ticks"]))
    return out


# 한 판 돌리기 ----------------------------------------------------------------------------


def _fingerprint(view, known_cost: np.ndarray) -> str:
    h = hashlib.blake2b(digest_size=16)
    for arr in (view.point_prob, view.point_confirmed, view.field_estimate, view.damage_intensity, view.exposure,
                view.view, view.visited, view.threat_reach, view.known_blocked, known_cost):
        if arr is None:
            h.update(b"none")
        else:
            a = np.ascontiguousarray(arr)
            h.update(str(a.dtype).encode() + str(a.shape).encode())
            h.update(a.tobytes())
    return h.hexdigest()


def _dose(world) -> dict[str, float]:
    """이번 틱에 받은 피해 (World._apply_damage와 같은 계산, 위험별)."""
    out = {}
    for layer in world.layers:
        if isinstance(layer, FieldLayer) and layer.spec.damage is Damage.CUMULATIVE:
            d = float(layer.concentration(world.pos)) * float(layer.spec.damage_per_tick)
            if d > 0.0:
                out[layer.spec.name] = out.get(layer.spec.name, 0.0) + d
    return out


class _Recorder:
    def __init__(self, inner, model=None):
        self.inner = inner
        self.model = model
        self.decisions: list[dict[str, Any]] = []

    def _probs(self, obs: dict[str, np.ndarray], mask: np.ndarray) -> np.ndarray:
        import torch

        with torch.no_grad():
            obs_t, _ = self.model.policy.obs_to_tensor(obs)
            dist = self.model.policy.get_distribution(obs_t, action_masks=mask[None])
            return dist.distribution.probs[0].cpu().numpy().astype(np.float64)

    def act(self, obs: dict[str, np.ndarray], info: dict[str, Any]) -> int:
        a = int(self.inner.act(obs, info))
        mask = np.asarray(info["action_mask"], dtype=bool)
        rec = {
            "t": int(info["t"]), "pos": tuple(int(x) for x in info["view"].pos), "action": a,
            "cell": tuple(int(x) for x in info["candidates"][a]),
            "cells": info["candidates"].copy(), "mask": mask.copy(),
            "obs": {k: np.array(v, copy=True) for k, v in obs.items()},
        }
        if self.model is not None:
            rec["probs"] = self._probs(obs, mask)
        self.decisions.append(rec)
        return a


def run_policy(kind: str, d_seed: int, board: int, verdict) -> tuple[dict[str, Any], AriadneEnv]:
    config = CONFIG_D if kind == "D" else CONFIG_G
    overrides = load_rl_config(config)["overrides"]
    env = AriadneEnv(SCENARIO, overrides)
    env.world_factory = _factory(verdict)
    if kind == "D":
        rec = _Recorder(_MODELS[d_seed], _MODELS[d_seed].model)
    else:
        rec = _Recorder(make_agent("greedy", load_config(SCENARIO, overrides), board))
    ticks: list[dict[str, Any]] = []
    norm = float(env.cfg["obs"]["max_damage_per_tick"])
    known: dict[str, np.ndarray] = {}

    def remember(world):
        view = world.public_view()
        known["est"] = view.damage_intensity.astype(np.float64) * norm  # 알려진 틱당 피해 추정
        known["risk"] = view.risk_map().astype(np.float64)
        # 보조 진단 (11/26, 결과를 본 뒤 더함): 칸마다 추정 피해가 처음 0보다 커진 틱
        first = known.setdefault("first", np.full(known["est"].shape, np.inf))
        first[(known["est"] > 0.0) & np.isinf(first)] = world.t
        return view

    def _walk(world) -> dict[str, Any]:
        return {"budget": float(world.budget), "next": tuple(int(x) for x in world.path[0]) if world.path else None}

    def hook(world) -> None:
        dose = _dose(world)
        est = float(known["est"][world.pos])
        risk = float(known["risk"][world.pos])
        first_known = float(known["first"][world.pos])  # 들어가기 전까지 처음 안 틱 (모르면 inf)
        view = remember(world)
        ticks.append({"t": int(world.t), "pos": tuple(int(x) for x in world.pos), "hp": float(world.hp), "dose": dose,
                      "est_before": est, "risk_before": risk, "first_known": first_known,
                      "fp": _fingerprint(view, world.known_cost), **_walk(world)})

    env.on_tick = hook
    obs, info = env.reset(seed=board)
    view0 = remember(env.world)
    ticks.append({"t": 0, "pos": tuple(int(x) for x in env.world.pos), "hp": float(env.world.hp), "dose": {},
                  "est_before": 0.0, "risk_before": 0.0, "first_known": math.inf,
                  "fp": _fingerprint(view0, env.world.known_cost), **_walk(env.world)})
    done = False
    while not done:
        action = rec.act(obs, info)
        obs, _, done, _, info = env.step(action)
    w = env.world
    for i, row in enumerate(ticks):
        if row["t"] != i:
            raise RuntimeError(f"틱 기록이 이어지지 않습니다: {i} → {row['t']}")
    return {"outcome": w.outcome.name, "ticks": int(w.t), "hp": float(w.hp), "tick_rows": ticks,
            "decisions": rec.decisions}, env


def _path_sum(f: float) -> float:
    """관측의 길 위험 합 특징(1 − exp(−합))을 합으로 되돌린다 (scale 1)."""
    return math.inf if f >= 1.0 else -math.log1p(-f)


def _choice(dec: dict[str, Any]) -> dict[str, Any]:
    cand = dec["obs"]["cand"]
    a = dec["action"]
    allowed = np.flatnonzero(dec["mask"])
    sums = np.array([_path_sum(float(cand[i, COL_PATH_SUM])) for i in range(len(cand))])
    order = sorted(allowed, key=lambda i: (sums[i], i))
    return {
        "t": dec["t"], "cell": dec["cell"], "action": a,
        "cell_risk": float(cand[a, COL_CELL]), "path_sum": float(sums[a]), "path_max": float(cand[a, COL_PATH_MAX]),
        "progress": float(cand[a, COL_PROGRESS]), "travel": float(cand[a, COL_TRAVEL]),
        "is_goal": bool(cand[a, 1] > 0.5), "allowed": int(allowed.size),
        "min_path_sum": float(sums[allowed].min()), "path_rank": int(order.index(a)) + 1,
    }


def _obs_diff(a: dict[str, Any], b: dict[str, Any]) -> dict[str, str]:
    """정책 입력과 후보·마스크를 비교한다. 다른 것만 {이름: 설명}."""
    out = {}
    for key in sorted(set(a["obs"]) | set(b["obs"])):
        x, y = a["obs"].get(key), b["obs"].get(key)
        if x is None or y is None or x.shape != y.shape:
            out[key] = "모양 다름"
        elif not np.array_equal(x, y):
            diff = np.abs(x.astype(np.float64) - y.astype(np.float64))
            out[key] = f"{int((diff > 0).sum())}칸 다름, 최대 {diff.max():.4g}"
    if not np.array_equal(a["cells"], b["cells"]):
        out["후보 칸"] = "다름"
    if not np.array_equal(a["mask"], b["mask"]):
        out["마스크"] = "다름"
    return out


def _dose_after(rows: list[dict[str, Any]], start: int) -> dict[str, Any]:
    after = [r for r in rows if r["t"] >= start]
    total = [sum(r["dose"].values()) for r in after]
    out: dict[str, Any] = {"end_t": rows[-1]["t"]}
    for w in WINDOWS:
        out[f"dose_{w}"] = float(sum(total[:w]))
    out["dose_end"] = float(sum(total))
    out["unknown_end"] = float(sum(t for t, r in zip(total, after) if r["est_before"] <= 0.0))
    out["known_est_end"] = float(sum(r["est_before"] for r in after))  # 들어가기 전 공개 추정 피해의 합
    names = sorted({k for r in after for k in r["dose"]})
    out["by_hazard"] = {n: float(sum(r["dose"].get(n, 0.0) for r in after)) for n in names}
    out["hp_start"] = float(rows[start - 1]["hp"]) if start >= 1 else float(rows[0]["hp"])
    return out


def run_case(task: tuple) -> dict[str, Any]:
    group, d_seed, board, verdict, expect = task
    started = time.perf_counter()
    if d_seed not in _MODELS:
        from ariadne_nav.rl.agent import PPOAgent

        _MODELS[d_seed] = PPOAgent(RUNS / f"split_D_timeout_seed{d_seed}" / "final.zip")
    runs, envs = {}, {}
    for kind in ("D", "G"):
        runs[kind], envs[kind] = run_policy(kind, d_seed, board, verdict)
    row: dict[str, Any] = {"group": group, "d_seed": d_seed, "board": board, "b_outcome": expect["B"][0]}
    for kind in ("D", "G"):
        row[f"{kind}_outcome"] = runs[kind]["outcome"]
        row[f"{kind}_ticks"] = runs[kind]["ticks"]
        row[f"{kind}_reproduced"] = (runs[kind]["outcome"], runs[kind]["ticks"]) == expect[kind]
        row[f"{kind}_decisions"] = len(runs[kind]["decisions"])

    td, tg = runs["D"]["tick_rows"], runs["G"]["tick_rows"]
    n = min(len(td), len(tg))
    T = next((i for i in range(n) if td[i]["pos"] != tg[i]["pos"]), None)
    row["T"] = T
    if T is None:
        row["seconds"] = round(time.perf_counter() - started, 1)
        return {"row": row}
    row["T_frac"] = round(T / envs["D"].world.max_ticks, 3)
    row["last_common_pos"] = td[T - 1]["pos"]
    fp_bad = next((i for i in range(T) if td[i]["fp"] != tg[i]["fp"]), None)
    row["public_same_until_T"] = fp_bad is None
    row["public_first_diff_t"] = "" if fp_bad is None else fp_bad
    row["hp_at_T"] = td[T - 1]["hp"]

    dd, dg = runs["D"]["decisions"], runs["G"]["decisions"]
    first = next((i for i in range(min(len(dd), len(dg))) if dd[i]["t"] != dg[i]["t"] or dd[i]["cell"] != dg[i]["cell"]), None)
    row["first_choice_diff_k"] = first
    row["first_choice_diff_t"] = "" if first is None else min(dd[first]["t"], dg[first]["t"])
    row["first_choice_same_t"] = "" if first is None else dd[first]["t"] == dg[first]["t"]
    kd = max(i for i, d in enumerate(dd) if d["t"] < T)
    kg = max(i for i, d in enumerate(dg) if d["t"] < T)
    row["D_k"], row["G_k"] = kd, kg
    row["same_decision_tick"] = dd[kd]["t"] == dg[kg]["t"]
    diff = _obs_diff(dd[kd], dg[kg]) if row["same_decision_tick"] else {"판단 틱": f"D {dd[kd]['t']}, Greedy {dg[kg]['t']}"}
    row["obs_same"] = not diff
    row["obs_diff"] = json.dumps(diff, ensure_ascii=False)

    for kind, dec in (("D", dd[kd]), ("G", dg[kg])):
        for key, value in _choice(dec).items():
            row[f"{kind}_choice_{key}"] = value
    p = dd[kd]["probs"]
    row["D_p_own"] = float(p[dd[kd]["action"]])
    same_menu = row["same_decision_tick"] and np.array_equal(dd[kd]["cells"], dg[kg]["cells"])
    row["D_p_greedy_choice"] = float(p[dg[kg]["action"]]) if same_menu else ""
    row["D_rank_greedy_choice"] = int((p > p[dg[kg]["action"]]).sum()) + 1 if same_menu else ""

    for kind, rows in (("D", td), ("G", tg)):
        after = _dose_after(rows, T)
        for key, value in after.items():
            row[f"{kind}_{key}"] = json.dumps(value) if isinstance(value, dict) else value
        whole = _dose_after(rows, 1)
        row[f"{kind}_dose_total"] = whole["dose_end"]
        row[f"{kind}_unknown_total"] = whole["unknown_end"]

    # 설명 가: 죽은 쪽이 갈린 판단에서 길 위험 합이 더 높은 후보를 골랐나
    died, lived = ("D", "G") if group == "fail" else ("G", "D")
    delta = row[f"{died}_choice_path_sum"] - row[f"{lived}_choice_path_sum"]
    row["died"] = died
    row["path_sum_died_minus_lived"] = delta
    row["explain_a"] = "죽은 쪽이 높음" if delta > EPS else ("산 쪽이 높음" if delta < -EPS else "같음")
    dose = row[f"{died}_dose_end"]
    row["died_unknown_share_after_T"] = row[f"{died}_unknown_end"] / dose if dose > 0 else ""
    dose_l = row[f"{lived}_dose_end"]
    row["lived_unknown_share_after_T"] = row[f"{lived}_unknown_end"] / dose_l if dose_l > 0 else ""

    # 보조 진단 (11/26, 결과를 본 뒤 더함. 판정에 안 씀) ------------------------------------
    for kind, rows in (("D", td), ("G", tg)):
        decs = runs[kind]["decisions"]
        dosed = [r for r in rows if sum(r["dose"].values()) > 0.0]
        total = sum(sum(r["dose"].values()) for r in dosed)
        lead8 = known_dec = 0.0
        for r in dosed:
            d = sum(r["dose"].values())
            if r["t"] - r["first_known"] >= 8:
                lead8 += d
            gov = max(x["t"] for x in decs if x["t"] < r["t"])  # 이 틱의 이동을 정한 판단
            if r["first_known"] <= gov:
                known_dec += d
        row[f"{kind}_dose_lead8_share"] = lead8 / total if total > 0 else ""
        row[f"{kind}_dose_known_at_decision_share"] = known_dec / total if total > 0 else ""
        leads = [r["t"] - r["first_known"] for r in dosed if math.isfinite(r["first_known"])]
        row[f"{kind}_lead_median"] = float(np.median(leads)) if leads else ""
        first_dose = dosed[0] if dosed else None
        row[f"{kind}_first_dose_t"] = first_dose["t"] if first_dose else ""
        # 첫 피폭 뒤 판단들: 고른 후보의 길 위험 합이 허용 후보 중 최소보다 컸나
        after = [x for x in decs if first_dose and x["t"] >= first_dose["t"]]
        choices = [_choice(x) for x in after]
        row[f"{kind}_decisions_after_first_dose"] = len(choices)
        row[f"{kind}_riskier_than_min_after_first_dose"] = sum(c["path_sum"] > c["min_path_sum"] + EPS for c in choices)
        row[f"{kind}_goal_after_first_dose"] = sum(c["is_goal"] for c in choices)
    # 죽은 쪽이 처음 피폭될 때 이미 막다른 상태였나 (신 판정, 숨은 정보는 사후 분석에만 쓴다)
    first_dead = next((r for r in (td if died == "D" else tg) if sum(r["dose"].values()) > 0.0), None)
    row["died_first_dose_solvable"] = ""
    if first_dead is not None:
        from ariadne_nav.core.solver import Solver, State
        from ariadne_nav.rl import board_cache

        fresh = board_cache.ReplayWorld(envs[died].cfg, board, verdict)
        solver = Solver(fresh.board, fresh.zone, fresh.layers, fresh.max_ticks, fresh.mode, fresh.goal, fresh.graph)
        t0 = time.perf_counter()
        # 피해를 받기 직전 틱의 상태 (그 틱부터 다르게 걸을 수 있었나)
        before = (td if died == "D" else tg)[first_dead["t"] - 1]
        row["died_first_dose_solvable"] = bool(solver.solvable(State(before["t"], before["pos"], before["hp"], before["budget"], before["next"])))
        row["solve_seconds"] = round(time.perf_counter() - t0, 1)
    decisions_out = []
    for kind in ("D", "G"):
        for k, x in enumerate(runs[kind]["decisions"]):
            c = _choice(x)
            decisions_out.append({"group": group, "d_seed": d_seed, "board": board, "policy": kind, "k": k, "t": c["t"],
                                  "row": x["pos"][0], "col": x["pos"][1], "chosen_row": c["cell"][0], "chosen_col": c["cell"][1],
                                  "is_goal": c["is_goal"], "cell_risk": c["cell_risk"], "path_sum": c["path_sum"],
                                  "path_max": c["path_max"], "min_path_sum": c["min_path_sum"], "path_rank": c["path_rank"],
                                  "allowed": c["allowed"], "progress": c["progress"]})

    _draw(group, d_seed, board, envs, runs, T, died)
    row["seconds"] = round(time.perf_counter() - started, 1)
    ticks_out = []
    for kind, rows in (("D", td), ("G", tg)):
        for r in rows:
            ticks_out.append({"group": group, "d_seed": d_seed, "board": board, "policy": kind, "t": r["t"],
                              "row": r["pos"][0], "col": r["pos"][1], "hp": round(r["hp"], 4),
                              "dose": round(sum(r["dose"].values()), 6),
                              **{f"dose_{k}": round(v, 6) for k, v in r["dose"].items()},
                              "est_before": round(r["est_before"], 6), "risk_before": round(r["risk_before"], 6)})
    menu = []
    for kind, dec in (("D", dd[kd]), ("G", dg[kg])):
        cand = dec["obs"]["cand"]
        for i in range(len(cand)):
            menu.append({"group": group, "d_seed": d_seed, "board": board, "policy": kind, "t": dec["t"], "index": i,
                         "row": int(dec["cells"][i][0]), "col": int(dec["cells"][i][1]), "allowed": bool(dec["mask"][i]),
                         "chosen": i == dec["action"], "cell_risk": float(cand[i, COL_CELL]),
                         "path_sum": _path_sum(float(cand[i, COL_PATH_SUM])), "path_max": float(cand[i, COL_PATH_MAX]),
                         "progress": float(cand[i, COL_PROGRESS]), "travel": float(cand[i, COL_TRAVEL]),
                         "is_goal": bool(cand[i, 1] > 0.5),
                         "D_prob": float(dec["probs"][i]) if "probs" in dec else ""})
    return {"row": row, "ticks": ticks_out, "menu": menu, "decisions": decisions_out}


# 그림 -------------------------------------------------------------------------------------


def _draw(group: str, d_seed: int, board: int, envs: dict, runs: dict, T: int, died: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import patheffects
    from matplotlib.lines import Line2D

    from ariadne_nav.viz.render import INK_SOFT, draw_view, setup_font

    setup_font()
    world = envs[died].world
    world.trail = []  # 길은 아래에서 두 정책 모두 같은 방식으로 그린다
    world.path = []
    colors = {"D": "#1F2A44", "G": "#0E8A5F"}
    names = {"D": "D", "G": "Greedy"}
    fig, ax = plt.subplots(figsize=(7.0, 7.6), dpi=130)
    handles = draw_view(ax, world, "oracle", legend=False)
    casing = [patheffects.withStroke(linewidth=3.6, foreground="white", alpha=0.85)]
    pts = []
    for kind in ("D", "G"):
        pos = np.array([r["pos"] for r in runs[kind]["tick_rows"]])
        pts.append(pos)
        ax.plot(pos[:, 1], pos[:, 0], color=colors[kind], linewidth=1.8, zorder=8, path_effects=casing,
                linestyle="-" if kind == "D" else (0, (4, 2)))
        end = runs[kind]["outcome"]
        handles.append(Line2D([], [], color=colors[kind], linewidth=2, linestyle="-" if kind == "D" else (0, (4, 2)),
                              label=f"{names[kind]} ({'성공' if end == 'SUCCESS' else '사망' if end.startswith('DEAD') else end} {runs[kind]['ticks']}틱)"))
    split = runs["D"]["tick_rows"][T - 1]["pos"]
    ax.scatter([split[1]], [split[0]], marker="D", s=70, c="white", edgecolors="#B4231A", linewidths=2.0, zorder=9)
    handles.append(Line2D([], [], marker="D", markersize=7, markerfacecolor="white", markeredgecolor="#B4231A",
                          markeredgewidth=2, linestyle="", label=f"갈린 곳 ({T}틱)"))
    allpts = np.vstack(pts + [np.array([world.goal])])
    lo, hi = allpts.min(axis=0) - 14, allpts.max(axis=0) + 14
    side = max(hi - lo)
    mid = (lo + hi) / 2
    h, w = world.board.shape
    ax.set_xlim(max(-0.5, mid[1] - side / 2), min(w - 0.5, mid[1] + side / 2))
    ax.set_ylim(min(h - 0.5, mid[0] + side / 2), max(-0.5, mid[0] - side / 2))
    tag = "실패" if group == "fail" else "대조"
    ax.set_title(f"[{tag}] D 시드 {d_seed} · 판 {board}", loc="left", fontsize=12, fontweight="bold", pad=20)
    ax.text(0.0, 1.012, f"실제 위험은 {names[died]}가 죽은 {world.t}틱의 상태 · B는 시간 초과", transform=ax.transAxes,
            fontsize=8.5, color=INK_SOFT)
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3, fontsize=8, frameon=False,
              labelcolor=INK_SOFT)
    fig.tight_layout()
    path = OUT / "maps" / f"{group}_s{d_seed}_{board}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


# 실행과 요약 -------------------------------------------------------------------------------


def cmd_run(workers: int) -> None:
    cases = select_cases()
    if cases != EXPECTED:
        raise SystemExit(f"기록에서 고른 판이 미리 적은 판과 다릅니다: {cases}")
    old = old_results()
    cfg = load_rl_config(CONFIG_G)
    verdicts = {seed: v for s, seed, v in boards(cfg, role="validation") if s == SCENARIO}
    tasks = []
    for group, items in cases.items():
        for d_seed, board in items:
            expect = {k: old[(k, d_seed, board)] for k in ("B", "D", "G")}
            tasks.append((group, d_seed, board, verdicts[board], expect))
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(run_case, tasks, chunksize=1))
    rows = [r["row"] for r in results]
    write_rows(OUT / "cases.csv", rows)
    write_rows(OUT / "ticks.csv", [t for r in results for t in r.get("ticks", [])])
    write_rows(OUT / "menus.csv", [m for r in results for m in r.get("menu", [])])
    write_rows(OUT / "decisions.csv", [d for r in results for d in r.get("decisions", [])])
    bad = [(r["group"], r["d_seed"], r["board"]) for r in rows if not (r["D_reproduced"] and r["G_reproduced"])]
    print(f"{len(rows)}판, {(time.perf_counter() - started) / 60:.1f}분. 기존 기록과 다른 판: {bad}")
    if bad:
        raise SystemExit("기존 기록과 결과가 다른 판이 있습니다. 멈추고 확인합니다")
    cmd_summary()


def _f(x: str | float, nd: int = 2) -> str:
    if x == "" or x is None:
        return "-"
    v = float(x)
    if math.isinf(v):
        return "inf"
    return f"{v:.{nd}f}"


def _end(outcome: str) -> str:
    return {"SUCCESS": "성공", "DEAD_HAZARD": "사망", "TIMEOUT": "시간 초과"}.get(outcome, outcome)


def cmd_summary() -> None:
    rows = read_rows(OUT / "cases.csv")
    lines = [f"방사능 검증 판 {len(rows)}판 (D = 시간 초과 −10, 각 시드 final.zip 결정적). 탐색용이다.",
             f"재현: D {sum(r['D_reproduced'] == 'True' for r in rows)}/{len(rows)}, "
             f"Greedy {sum(r['G_reproduced'] == 'True' for r in rows)}/{len(rows)}"]
    verdict: dict[str, Any] = {}
    for group in ("fail", "contrast"):
        sub = [r for r in rows if r["group"] == group]
        lines.append(f"\n## {GROUP_NAMES[group]} {len(sub)}판")
        for r in sub:
            lines.append(f"\n### D 시드 {r['d_seed']} · 판 {r['board']}: D {_end(r['D_outcome'])} {r['D_ticks']}틱, "
                         f"Greedy {_end(r['G_outcome'])} {r['G_ticks']}틱, B {_end(r['b_outcome'])}")
            lines.append(f"- 이동이 갈린 틱 T = {r['T']} (제한의 {float(r['T_frac']):.0%}), 그때 체력 {_f(r['hp_at_T'], 1)}. "
                         f"고른 중간목표가 처음 다른 판단: {r['first_choice_diff_k']}번째 (틱 {r['first_choice_diff_t']}"
                         f"{', 같은 틱' if r['first_choice_same_t'] == 'True' else ', 판단 틱이 다름'})")
            same_pub = "예" if r["public_same_until_T"] == "True" else f"아니오 (처음 다른 틱 {r['public_first_diff_t']})"
            diff = json.loads(r["obs_diff"])
            same_obs = "예 (정책 입력·후보·마스크 모두 같음)" if r["obs_same"] == "True" else "아니오: " + ", ".join(f"{k} {v}" for k, v in diff.items())
            lines.append(f"- T 전까지 매 틱 공개 정보 같음: {same_pub}. 갈린 판단(틱 D {r['D_choice_t']}, Greedy {r['G_choice_t']})의 관측 같음: {same_obs}")
            lines.append("  | 고른 후보 | 칸 위험 | 길 위험 합 | 길 위험 최대 | 길 위험 순위(허용 중) | 목표 쪽 전진 | D가 준 확률 |")
            for kind, name in (("D", "D"), ("G", "Greedy")):
                prob = _f(r["D_p_own"], 3) if kind == "D" else _f(r["D_p_greedy_choice"], 3)
                goal = " (목표)" if r[f"{kind}_choice_is_goal"] == "True" else ""
                lines.append(f"  | {name} {r[f'{kind}_choice_cell']}{goal} | {_f(r[f'{kind}_choice_cell_risk'], 3)} | "
                             f"{_f(r[f'{kind}_choice_path_sum'], 3)} | {_f(r[f'{kind}_choice_path_max'], 3)} | "
                             f"{r[f'{kind}_choice_path_rank']}/{r[f'{kind}_choice_allowed']} | "
                             f"{_f(r[f'{kind}_choice_progress'], 3)} | {prob} |")
            lines.append("  | T 뒤 실제 피폭 | +8 | +16 | +32 | +64 | 끝까지 | 모르고 받음 | 들어가기 전 추정 합 | 위험별 |")
            for kind, name in (("D", "D"), ("G", "Greedy")):
                hz = json.loads(r[f"{kind}_by_hazard"])
                lines.append(f"  | {name} | " + " | ".join(_f(r[f"{kind}_dose_{w}"], 1) for w in WINDOWS)
                             + f" | {_f(r[f'{kind}_dose_end'], 1)} | {_f(r[f'{kind}_unknown_end'], 1)} | "
                             f"{_f(r[f'{kind}_known_est_end'], 1)} | " + ", ".join(f"{k} {v:.1f}" for k, v in hz.items()) + " |")
            if r.get("D_first_dose_t") is not None:
                died = r["died"]
                sol = {"True": "살 길 있음", "False": "이미 막다른 상태", "": "-"}[r["died_first_dose_solvable"]]
                parts = []
                for kind, name in (("D", "D"), ("G", "Greedy")):
                    if r[f"{kind}_first_dose_t"] == "":
                        parts.append(f"{name} 피폭 없음")
                        continue
                    parts.append(f"{name} 첫 피폭 {r[f'{kind}_first_dose_t']}틱, 판단 때 이미 안 칸에서 받은 피폭 "
                                 f"{float(r[f'{kind}_dose_known_at_decision_share']):.0%}, 8틱 이상 전에 안 칸 "
                                 f"{float(r[f'{kind}_dose_lead8_share']):.0%}, 그 뒤 판단 {r[f'{kind}_decisions_after_first_dose']}번 중 "
                                 f"길 위험이 최소보다 큰 후보 {r[f'{kind}_riskier_than_min_after_first_dose']}번·목표 {r[f'{kind}_goal_after_first_dose']}번")
                lines.append(f"- 보조 (결과를 본 뒤 더함): 죽은 쪽({'D' if died == 'D' else 'Greedy'})이 첫 피폭 직전 {sol}. " + " / ".join(parts))
        died = [r for r in sub]
        counts = {k: sum(r["explain_a"] == k for r in died) for k in ("죽은 쪽이 높음", "산 쪽이 높음", "같음")}
        shares = [float(r["died_unknown_share_after_T"]) for r in died if r["died_unknown_share_after_T"] != ""]
        over = sum(s > 0.5 for s in shares)
        share_text = (f" 죽은 쪽 피폭(T 뒤) 중 모르고 받은 비율이 50% 넘는 판 {over}/{len(shares)} (중앙값 {np.median(shares):.0%})."
                      if shares else "")
        lines.append(f"\n**{GROUP_NAMES[group]} 묶음 정리**: 갈린 판단의 길 위험 합 — "
                     + ", ".join(f"{k} {v}" for k, v in counts.items()) + "." + share_text)
        lines.append(f"- 관측: T 전 공개 정보 같음 {sum(r['public_same_until_T'] == 'True' for r in sub)}/{len(sub)}, "
                     f"갈린 판단이 같은 틱 {sum(r['same_decision_tick'] == 'True' for r in sub)}/{len(sub)}, "
                     f"정책 입력까지 같음 {sum(r['obs_same'] == 'True' for r in sub)}/{len(sub)}")
        lines.append(f"- T의 위치(제한 대비) 중앙값 {np.median([float(r['T_frac']) for r in sub]):.0%}, "
                     f"T 뒤 피폭 끝까지 중앙값: D {np.median([float(r['D_dose_end']) for r in sub]):.1f}, "
                     f"Greedy {np.median([float(r['G_dose_end']) for r in sub]):.1f}")
        if sub and "died_first_dose_solvable" in sub[0]:
            def died_val(r, key):
                return r[f"{r['died']}_{key}"]

            def lived_val(r, key):
                return r[f"{'G' if r['died'] == 'D' else 'D'}_{key}"]

            kd = [float(died_val(r, "dose_known_at_decision_share")) for r in sub if died_val(r, "dose_known_at_decision_share") != ""]
            kl = [float(lived_val(r, "dose_known_at_decision_share")) for r in sub if lived_val(r, "dose_known_at_decision_share") != ""]
            l8 = [float(died_val(r, "dose_lead8_share")) for r in sub if died_val(r, "dose_lead8_share") != ""]
            sol = [r["died_first_dose_solvable"] for r in sub]
            n_dec = sum(int(died_val(r, "decisions_after_first_dose")) for r in sub)
            n_risk = sum(int(died_val(r, "riskier_than_min_after_first_dose")) for r in sub)
            n_goal = sum(int(died_val(r, "goal_after_first_dose")) for r in sub)
            lines.append(f"- 보조 (결과를 본 뒤 더함, 판정에 안 씀): 죽은 쪽이 첫 피폭 직전 살 길 있음 {sol.count('True')}, "
                         f"이미 막다른 상태 {sol.count('False')}. 죽은 쪽 피폭 중 그 이동을 정한 판단 때 이미 안 칸에서 받은 비율 "
                         f"중앙값 {np.median(kd):.0%} (산 쪽 {np.median(kl):.0%}, 피폭된 판 {len(kl)}), "
                         f"8틱 이상 전에 안 칸 중앙값 {np.median(l8):.0%}. 죽은 쪽의 첫 피폭 뒤 판단 {n_dec}번 중 "
                         f"길 위험 합이 허용 후보 최소보다 큰 후보를 고른 판단 {n_risk}번, 목표를 고른 판단 {n_goal}번")
        verdict[group] = {"설명 가": counts, "죽은 쪽 모르고 받은 비율 50% 초과": f"{over}/{len(shares)}",
                          "과반 죽은 쪽이 높음": counts["죽은 쪽이 높음"] * 2 > len(sub),
                          "과반 모르고 받음": over * 2 > len(sub)}
    a_fail, a_con = verdict["fail"]["과반 죽은 쪽이 높음"], verdict["contrast"]["과반 죽은 쪽이 높음"]
    if a_fail and a_con:
        text = "같은 설명(갈린 판단의 공개 위험 차이)이 성공과 실패를 모두 설명한다"
    elif a_fail or a_con:
        text = f"한쪽 묶음만 설명한다 ({'실패' if a_fail else '대조'} 묶음)"
    else:
        text = "갈린 판단의 공개 위험 차이로는 설명되지 않는다"
    verdict["판정 (설명 가)"] = text
    if verdict["fail"]["과반 모르고 받음"] and verdict["contrast"]["과반 모르고 받음"]:
        verdict["함께 적음"] = "두 묶음 모두 죽은 쪽 피폭의 과반이 모르고 받은 것이다: 숨은 위험에서 갈렸다는 설명과 맞는다"
    lines.append(f"\n## 판정 (PROGRESS.md 11/26 규칙, 탐색용): {text}")
    if "함께 적음" in verdict:
        lines.append(f"- {verdict['함께 적음']}")
    out = "\n".join(lines)
    print(out)
    (OUT / "summary.txt").write_text(out + "\n", encoding="utf-8")
    (OUT / "verdict.json").write_text(json.dumps(verdict, ensure_ascii=False, indent=1), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=("run", "summary"))
    parser.add_argument("--workers", type=int, default=9)
    args = parser.parse_args()
    if args.cmd == "run":
        cmd_run(args.workers)
    else:
        cmd_summary()


if __name__ == "__main__":
    main()
