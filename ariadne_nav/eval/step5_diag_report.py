"""step5_diag 결과를 표와 그림으로 묶는다. 해석은 사람이 따로 적는다.

실행: python -m ariadne_nav.eval.step5_diag report --run outputs/rl/ppo_main_seed0
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from ariadne_nav.eval.report import wilson
from ariadne_nav.eval.step5_diag import NAMES, checkpoint_list, pair, read_rows, success_map
from ariadne_nav.rl.settings import load_rl_config

# 차트 색 (dataviz 기본 팔레트: 범주 1~3 + 무채색)
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
OUTCOME_LABEL = {"SUCCESS": "성공", "DEAD_INSTANT": "즉사", "DEAD_LETHAL": "확률적 치명", "DEAD_HAZARD": "누적 피해", "TIMEOUT": "시간 초과"}


def pct(x: float) -> str:
    return f"{x:.1%}"


def labels(best: str, half: str, first: str) -> dict[str, str]:
    return {
        "random": "Random", "greedy": "Greedy", "escape_v2_k2": "EscapeCount v2 k=2",
        f"ppo@{best}": f"PPO 최적 저장본 ({best}, 결정적)", f"ppo@{best}_sample": "PPO 최적 저장본 (확률대로)",
        "ppo@final": "PPO 최종 (결정적)", "ppo@final_sample": "PPO 최종 (확률대로)",
        f"ppo@{half}": "PPO 50만 판단 (결정적)", f"ppo@{half}_sample": "PPO 50만 판단 (확률대로)",
        f"ppo@{first}": "PPO 첫 저장본 10만 판단 (결정적)",
        "ppo_untrained_det": "재현한 미학습 모델 (결정적)*", "ppo_untrained_sample": "재현한 미학습 모델 (확률대로)*",
    }


def method_table(rows: list[dict], methods: list[str], names: dict[str, str], scenario: str | None) -> list[str]:
    lines = [
        "| 방법 | 성공 (95% 구간) | 시간 초과 | 사망 원인별 비율 | 성공한 판 도착 틱 평균 (중앙값) |",
        "|---|---|---|---|---|",
    ]
    for m in methods:
        mine = [r for r in rows if r["method"] == m and (scenario is None or r["scenario"] == scenario)]
        if not mine:
            continue
        n = len(mine)
        ok = [r for r in mine if r["outcome"] == "SUCCESS"]
        low, high = wilson(len(ok), n)
        timeout = sum(r["outcome"] == "TIMEOUT" for r in mine) / n
        causes = Counter(r["cause"] for r in mine if r["outcome"] not in ("SUCCESS", "TIMEOUT"))
        cause_text = ", ".join(f"{c} {k / n:.1%}" for c, k in causes.most_common()) or "-"
        ticks = [int(r["ticks"]) for r in ok]
        tick_text = f"{np.mean(ticks):.0f} ({np.median(ticks):.0f})" if ticks else "-"
        lines.append(f"| {names.get(m, m)} | {pct(len(ok) / n)} ({pct(low)}~{pct(high)}) | {pct(timeout)} | {cause_text} | {tick_text} |")
    return lines


def pair_lines(rows: list[dict], pairs: list[tuple[str, str]], names: dict[str, str], scenarios: list[str]) -> list[str]:
    lines = [
        "| 비교 (앞 vs 뒤) | 판 | 앞만 성공 | 뒤만 성공 | 차이 (95% 구간) | McNemar p |",
        "|---|---|---|---|---|---|",
    ]
    for a, b in pairs:
        sa, sb = success_map(rows, a), success_map(rows, b)
        if not sa or not sb:
            continue
        for scope in scenarios + [None]:
            ka = {k: v for k, v in sa.items() if scope is None or k[0] == scope}
            kb = {k: v for k, v in sb.items() if scope is None or k[0] == scope}
            p = pair(ka, kb)
            low, high = p.interval
            where = NAMES[scope] if scope else "셋 합계"
            lines.append(
                f"| {names.get(a, a)} vs {names.get(b, b)} | {where} ({p.total}) | {p.wins} | {p.losses} "
                f"| {p.difference:+.1%} ({low:+.1%}~{high:+.1%}) | {p.p_value:.3f} |"
            )
    return lines


def _style(ax, title: str) -> None:
    ax.set_title(title, loc="left", fontsize=10.5, color=INK, fontweight="bold")
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK2, labelsize=8.5)
    ax.set_facecolor(SURFACE)


def plot_training(progress: list[dict], scenarios: list[str], path: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ariadne_nav.viz.render import setup_font

    setup_font()
    x = np.array([float(r["time/total_timesteps"]) for r in progress]) / 1e6

    def col(name: str) -> np.ndarray | None:
        if name not in progress[0]:
            return None
        return np.array([float(r[name]) if r[name] not in ("", None) else np.nan for r in progress])

    def smooth(y: np.ndarray, k: int = 9) -> np.ndarray:
        good = np.where(np.isfinite(y), y, 0.0)
        w = np.convolve(np.isfinite(y).astype(float), np.ones(k), "same")
        return np.convolve(good, np.ones(k), "same") / np.maximum(w, 1)

    panels = [
        ("train/entropy_loss", "정책 엔트로피 (= -entropy_loss)", lambda y: -y),
        ("train/explained_variance", "가치 설명력 (explained variance)", None),
        ("train/value_loss", "가치 손실 (value loss)", None),
        ("train/approx_kl", "정책 변화량 (approx KL)", None),
        ("train/clip_fraction", "잘린 비율 (clip fraction)", None),
    ]
    missing = []
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), facecolor=SURFACE)
    for ax, (name, title, fn) in zip(axes.flat, panels):
        y = col(name)
        _style(ax, title)
        if y is None:
            missing.append(name)
            ax.text(0.5, 0.5, "기록 없음", ha="center", va="center", color=MUTED, transform=ax.transAxes)
            continue
        y = fn(y) if fn else y
        ax.plot(x, y, color=BLUE, alpha=0.25, linewidth=1)
        ax.plot(x, smooth(y), color=BLUE, linewidth=2)
        if name == "train/entropy_loss":
            ax.axhline(math.log(16), color=MUTED, linestyle="--", linewidth=1)
            ax.text(x[-1], math.log(16), " ln 16 (후보 16개 균등)", color=INK2, fontsize=8, va="bottom", ha="right")
        ax.set_xlabel("학습 판단 (백만)", fontsize=8.5, color=INK2)
    ax = axes.flat[5]
    _style(ax, "학습 중 성공률 (최근 200판)")
    for scenario, color in zip(scenarios, (BLUE, ORANGE, AQUA)):
        y = col(f"success/{scenario}")
        if y is None:
            missing.append(f"success/{scenario}")
            continue
        ax.plot(x, smooth(y), color=color, linewidth=2, label=NAMES[scenario])
    ax.set_ylim(0.3, 0.75)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK2)
    ax.set_xlabel("학습 판단 (백만)", fontsize=8.5, color=INK2)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return missing


def plot_validation(table: list[dict], refs: dict[str, dict[str, float]], best: str, scenarios: list[str], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ariadne_nav.viz.render import setup_font

    setup_font()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), facecolor=SURFACE, sharey=True)
    steps = np.array([float(r["steps"]) for r in table]) / 1e6
    for ax, scenario in zip(axes, scenarios):
        _style(ax, f"{NAMES[scenario]} — 검증 판 100개")
        y = np.array([float(r[scenario]) for r in table])
        ax.plot(steps, y, color=BLUE, linewidth=2, marker="o", markersize=4, label="PPO 저장본 (결정적)")
        k = next(i for i, r in enumerate(table) if r["checkpoint"] == best)
        ax.plot(steps[k], y[k], marker="o", markersize=11, markerfacecolor="none", markeredgecolor=INK, markeredgewidth=1.5)
        for name, color, style in (("greedy", ORANGE, "-"), ("escape_v2_k2", AQUA, "-"), ("random", MUTED, "--"), ("ppo_untrained_det", MUTED, ":")):
            if name in refs:
                ax.axhline(refs[name][scenario], color=color, linestyle=style, linewidth=1.5)
        ax.set_xlabel("학습 판단 (백만)", fontsize=8.5, color=INK2)
        ax.set_ylim(0.2, 0.9)
    axes[0].set_ylabel("성공률", fontsize=9, color=INK2)
    from matplotlib.lines import Line2D

    handles = [
        Line2D([], [], color=BLUE, marker="o", linewidth=2, label="PPO 저장본 (결정적)"),
        Line2D([], [], color=INK, marker="o", markerfacecolor="none", linestyle="none", label="고른 저장본"),
        Line2D([], [], color=ORANGE, linewidth=1.5, label="Greedy"),
        Line2D([], [], color=AQUA, linewidth=1.5, label="EscapeCount v2 k=2"),
        Line2D([], [], color=MUTED, linestyle="--", linewidth=1.5, label="Random"),
        Line2D([], [], color=MUTED, linestyle=":", linewidth=1.5, label="재현한 미학습 모델"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=8.5, labelcolor=INK2)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def choice_lines(dec: list[dict], scenarios: list[str]) -> list[str]:
    lines = []
    for scope in scenarios + [None]:
        d = [r for r in dec if scope is None or r["scenario"] == scope]
        if not d:
            continue
        n = len(d)
        b = lambda key, rows=d: sum(r[key] == "True" for r in rows)  # noqa: E731
        allowed = [int(r["n_allowed"]) for r in d]
        goal_ok = [r for r in d if r["goal_allowed"] == "True"]
        goal_no = [r for r in d if r["goal_allowed"] != "True"]
        dist = Counter(allowed)
        slots = Counter(int(r["action"]) for r in d)
        ent = [float(r["entropy_norm"]) for r in d if r["entropy_norm"] not in ("", None)]
        lines += [
            f"**{NAMES[scope] if scope else '셋 합계'}** — 판단 {n}개",
            "",
            f"- 고를 수 있는 후보 수: 평균 {np.mean(allowed):.1f}, 1~2개뿐인 판단 {sum(a <= 2 for a in allowed) / n:.1%} "
            f"(1개 {dist[1] / n:.1%}, 2개 {dist[2] / n:.1%}). 분포: "
            + ", ".join(f"{k}개 {dist[k] / n:.1%}" for k in sorted(dist)),
            f"- 목표 칸 선택: 목표가 허용된 판단 {len(goal_ok)}개 중 PPO {b('chose_goal', goal_ok) / max(len(goal_ok), 1):.1%}, "
            f"같은 입력의 Greedy {b('greedy_chose_goal', goal_ok) / max(len(goal_ok), 1):.1%}. "
            f"목표가 마스크로 금지된 판단 {len(goal_no)}개 ({len(goal_no) / n:.1%}) 중 PPO가 목표를 고른 판단 {b('chose_goal', goal_no)}개",
            f"- 제자리(현재 위치) 후보 선택: {b('chose_here')}개 ({b('chose_here') / n:.1%}). 후보 규칙에 대기·현재 위치 후보는 없다",
            f"- Greedy와 같은 선택 (판단 직전 같은 관측·후보·마스크를 Greedy에도 줌): {b('same_as_greedy') / n:.1%} "
            f"(목표 허용 때 {b('same_as_greedy', goal_ok) / max(len(goal_ok), 1):.1%}, 목표 금지 때 {b('same_as_greedy', goal_no) / max(len(goal_no), 1):.1%})",
            f"- 정책 확률: 고른 후보 확률 평균 {np.mean([float(r['p_chosen']) for r in d]):.3f}, "
            f"가장 높은 확률 평균 {np.mean([float(r['p_max']) for r in d]):.3f}, "
            f"허용 후보 위의 엔트로피 / ln(허용 수) 평균 {np.mean(ent):.3f} (1이면 균등)",
            "- 후보 칸(슬롯)별 선택: " + ", ".join(f"{k}번 {slots[k] / n:.1%}" for k in sorted(slots)) + " (0번이 목표)",
            f"- 결정적 선택이 확률 최댓값과 같음: {b('argmax_match') / n:.1%}, 마스크 밖 선택: {n - b('chosen_allowed')}개",
            "",
        ]
    return lines


def failure_lines(episodes: list[dict], fails: list[dict], wins: list[dict], scenarios: list[str]) -> list[str]:
    lines = [
        "| 시나리오 | 실패 원인 | 실패 판 | 분석한 판 | 막다른 상태가 먼저 옴 | a. 단서 있음 (강함) | b. 다른 허용 후보로 회피 가능 | 마지막 판단에 살 후보 없음 | 그때 Greedy 선택은 살 길 남김 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for scenario in scenarios:
        failed = [e for e in episodes if e["scenario"] == scenario and e["outcome"] != "SUCCESS"]
        for cause, total in Counter(e["cause"] for e in failed).most_common():
            f = [r for r in fails if r["scenario"] == scenario and _cause_of(r, episodes) == cause]
            k = len(f)
            if not k:
                lines.append(f"| {NAMES[scenario]} | {cause} | {total} | 0 | - | - | - | - | - |")
                continue
            dead_end = sum(r["dead_end_before_end"] == "True" for r in f)
            clue = [r for r in f if r["clue_any"] != ""]
            clue_text = (f"{sum(r['clue_any'] == 'True' for r in clue) / len(clue):.0%} ({sum(r['clue_strong'] == 'True' for r in clue) / len(clue):.0%})"
                         if clue else "해당 없음")
            lines.append(
                f"| {NAMES[scenario]} | {cause} | {total} | {k} | {dead_end / k:.0%} | {clue_text} "
                f"| {sum(r['avoidable'] == 'True' for r in f) / k:.0%} | {sum(r['last_any_candidate_survives'] == 'False' for r in f) / k:.0%} "
                f"| {sum(r['greedy_would_survive'] == 'True' for r in f) / k:.0%} |"
            )
    ev = Counter(r["evidence"] for r in wins if r["evidence"])
    total_ev = sum(ev.values())
    lines += [
        "",
        f"c. 회피 가능했던 판단 {total_ev}개에서 공개 위험 지도(경로 위 최대 위험)로 본 비교: "
        + ", ".join(f"{k} {v} ({v / max(total_ev, 1):.0%})" for k, v in ev.most_common()),
    ]
    return lines


def _cause_of(fail: dict, episodes: list[dict]) -> str:
    for e in episodes:
        if e["scenario"] == fail["scenario"] and e["seed"] == fail["seed"]:
            return e["cause"]
    return "?"


def report(run: Path, config: str, out: Path) -> Path:
    cfg = load_rl_config(config)
    scenarios = cfg["train_scenarios"]
    best = json.loads((out / "best.json").read_text(encoding="utf-8"))
    ckpts = checkpoint_list(run)
    half = min(ckpts, key=lambda c: abs(c[1] - 500_000))[0]
    first = ckpts[0][0]
    names = labels(best["checkpoint"], half, first)
    ck_rows = read_rows(out / "checkpoint_episodes.csv")
    cmp_rows = read_rows(out / "compare_episodes.csv")
    rows = ck_rows + cmp_rows
    table = read_rows(out / "validation_checkpoints.csv")
    refs = {}
    for m in ("random", "greedy", "escape_v2_k2", "ppo_untrained_det"):
        mine = [r for r in cmp_rows if r["method"] == m]
        if mine:
            refs[m] = {s: float(np.mean([r["outcome"] == "SUCCESS" for r in mine if r["scenario"] == s])) for s in scenarios}

    progress = read_rows(run / "progress.csv")
    missing = plot_training(progress, scenarios, out / "fig_training.png")
    plot_validation(table, refs, best["checkpoint"], scenarios, out / "fig_validation.png")

    b = f"ppo@{best['checkpoint']}"
    main_methods = ["random", "greedy", "escape_v2_k2", b, f"{b}_sample"]
    learn_methods = ["ppo_untrained_det", "ppo_untrained_sample", f"ppo@{first}", f"ppo@{half}", f"ppo@{half}_sample",
                     "ppo@final", "ppo@final_sample", b, f"{b}_sample"]
    learn_methods = list(dict.fromkeys(learn_methods))

    text = [f"# Step 5 진단 표 ({run.name}, 검증 판 {len(table) and len([r for r in ck_rows if r['method'] == b])}개)", ""]
    text += ["## 1. 저장본 고르기", "",
             f"- 기준: {best['criterion']}", f"- 판: {best['boards']}",
             f"- 고른 저장본: `{best['checkpoint']}` ({int(best['steps']):,} 판단), 경로 `{best['path']}`",
             f"- 검증 판 성공률: " + ", ".join(f"{NAMES[s]} {pct(best[s])}" for s in scenarios) + f", 평균 {pct(best['mean'])}",
             f"- {best['note']}", "",
             "| 저장본 | 학습 판단 | " + " | ".join(NAMES[s] for s in scenarios) + " | 평균 |",
             "|---|---|" + "---|" * len(scenarios) + "---|"]
    for r in table:
        mark = " ★" if r["checkpoint"] == best["checkpoint"] else ""
        text.append(f"| {r['checkpoint']}{mark} | {int(r['steps']):,} | " + " | ".join(pct(float(r[s])) for s in scenarios) + f" | {pct(float(r['mean']))} |")
    text += ["", "![검증 판 성공률](fig_validation.png)", ""]

    text += ["## 2. 방법별 결과 (같은 검증 판)", "",
             "**탐색 결과다.** PPO 저장본을 이 판들로 골랐으므로 아래 숫자와 비교는 최종 성능이나 우월성의 근거가 아니다.", ""]
    for scope in scenarios + [None]:
        text += [f"### {NAMES[scope] if scope else '셋 합계'}", ""] + method_table(rows, main_methods, names, scope) + [""]
    text += ["### 같은 판끼리 짝지은 비교", ""]
    text += pair_lines(rows, [(b, "random"), (b, "greedy"), (b, "escape_v2_k2"), ("greedy", "random")], names, scenarios) + [""]

    text += ["## 3. 실제로 배웠는가", "",
             "\\* 원래 학습의 초기 모델은 저장되지 않았다. '재현한 미학습 모델'은 학습 코드와 같은 설정·학습 시드로 CPU에서 새로 만든 것이라 "
             "원래 초기 모델과 같다는 보장이 없다 (원래는 CUDA). 학습하지 않은 정책의 참고값으로만 쓴다.", ""]
    for scope in scenarios + [None]:
        text += [f"### {NAMES[scope] if scope else '셋 합계'}", ""] + method_table(rows, learn_methods, names, scope) + [""]
    text += pair_lines(rows, [(b, "ppo_untrained_det"), ("ppo@final", "ppo_untrained_det"), (f"ppo@{half}", "ppo_untrained_det"),
                              (b, "ppo@final"), (b, f"{b}_sample"), ("ppo_untrained_det", "random"),
                              (f"{b}_sample", "ppo_untrained_sample")], names, scenarios) + [""]

    text += ["## 4. 학습 기록", "", "![학습 기록](fig_training.png)", "",
             f"- 기록되지 않은 지표: {', '.join(missing) if missing else '없음 (요청한 다섯 지표가 모두 기록됨)'}"]
    for name in ("train/entropy_loss", "train/explained_variance", "train/value_loss", "train/approx_kl", "train/clip_fraction"):
        ys = [float(r[name]) for r in progress if r.get(name) not in ("", None)]
        if ys:
            k = max(len(ys) // 10, 1)
            text.append(f"- {name}: 처음 10% 평균 {np.mean(ys[:k]):.4g}, 마지막 10% 평균 {np.mean(ys[-k:]):.4g}, 최소 {min(ys):.4g}, 최대 {max(ys):.4g}")
    text.append("")

    dec = read_rows(out / "trace_decisions.csv")
    trace_eps = read_rows(out / "trace_episodes.csv")
    text += ["## 5. PPO의 후보 선택 (고른 저장본, 결정적, 검증 판 300개)", ""] + choice_lines(dec, scenarios)

    fails = read_rows(out / "failures.csv")
    wins = read_rows(out / "failure_decisions.csv")
    sample = json.loads((out / "failure_sample.json").read_text(encoding="utf-8")) if (out / "failure_sample.json").exists() else {}
    text += ["## 6. 실패 원인 (고른 저장본, 결정적)", "",
             f"- 분석한 실패 판: {len(fails)}개. 표본: {sample.get('method', '-')}, 시나리오마다 상한 {sample.get('max_failures_per_scenario')}",
             f"- 다시 돌린 판이 처음 기록과 같았는가: {sum(r['reproduced'] == 'True' for r in fails)}/{len(fails)}",
             f"- 살펴본 판단: 막다른 상태에 처음 들어간 틱(없으면 끝난 틱) 직전의 판단 최대 5개 (`Solver.first_dead_tick`). "
             "후보마다 그 판단 때의 공개 정보로 길을 짜서 `replan_every`틱 가 본 뒤 신이 살 길을 찾는지 본다 (`eval/filter_check.py`의 `_survives`와 같은 방식).",
             "- a. 단서: 나중에 죽은 칸(즉사·확률적 치명) 또는 다친 칸(누적 피해)의 공개 위험 지도 값이 그 판단 때 0보다 컸는가 (강함 = 후보 필터 문턱 0.5 이상).",
             "- b. 회피 가능: 고른 후보로는 살 길이 사라졌지만 허용된 다른 후보 중 살 길을 남기는 것이 있었는가. "
             "'마지막 판단에 살 후보 없음'은 판단 시점에 신의 살 길은 있었지만(정의상) 허용 후보 중 어느 것도 그 길을 남기지 못한 판이다. "
             "후보 밖 행동(대기, 다른 경로)으로는 살 수 있었다는 뜻이고, 회피 불가능하다는 뜻이 아니다.",
             "- c. 근거: 회피 가능했던 판단에서, 살 길을 남긴 후보 중 공개 위험이 가장 낮은 것과 고른 후보의 경로 위 최대 공개 위험을 비교했다.", ""]
    text += failure_lines(trace_eps, fails, wins, scenarios) + [""]
    path = out / "report.md"
    path.write_text("\n".join(text), encoding="utf-8")
    print(f"보고서: {path}")
    return path
