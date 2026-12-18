"""추출기 분리 짧은 실험(11/12)과 시간 초과 보상 짧은 실험(11/20, D) 그림. eval/step5_split.py의 결과 파일만 읽는다.

  python scripts/split_figures.py
결과: outputs/step5_split/fig_dynamics.png (학습 중 변화), fig_validation.png (검증 판 끝 이유)
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ariadne_nav.eval.report import wilson  # noqa: E402
from ariadne_nav.viz.render import setup_font  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "step5_split"
RUNS = {"A": "split_A_shared_seed0", "B": "split_B_separate_seed0", "C": "split_C_separate_lowvf_seed0",
        "D": "split_D_timeout_seed0"}
LABEL = {"A": "A 공유형", "B": "B 분리형", "C": "C 분리형 + vf_coef 0.001", "D": "D 분리형 + 시간 초과 -10", "greedy": "Greedy"}
COLOR = {"A": "#2a78d6", "B": "#eb6834", "C": "#1baf7a", "D": "#eda100", "greedy": "#8a8986"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e2dc"
# 끝 값이 비슷한 선의 이름표가 겹치지 않게 위아래로 민다 (점 단위)
LABEL_DY = {"g_pi_side": {"B": 7, "D": -7}, "clip_coef": {"A": -9, "B": 9, "D": 0}}


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def style(ax) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)


def per_rollout(cond: str, key: str) -> tuple[np.ndarray, np.ndarray]:
    by: dict[int, list[float]] = defaultdict(list)
    steps: dict[int, float] = {}
    for r in rows(ROOT / "outputs" / "rl" / RUNS[cond] / "probe_steps.csv"):
        i = int(float(r["rollout"]))
        by[i].append(float(r[key]))
        steps[i] = float(r["timesteps"])
    idx = sorted(by)
    return np.array([steps[i] for i in idx]) / 1e3, np.array([np.median(by[i]) for i in idx])


def end_label(ax, x, y, text, color, dy=0.0) -> None:
    ax.annotate(text, (x[-1], y[-1]), xytext=(6, dy), textcoords="offset points", va="center", fontsize=9, color=INK)
    ax.plot([x[-1]], [y[-1]], "o", color=color, markersize=5, markeredgecolor="white", markeredgewidth=1)


def fig_dynamics() -> None:
    probs = [r for r in rows(OUT / "fixed_probs.csv") if r["scenario"] == "all" and r["model"] != "final"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    ax = axes[0]
    for cond in RUNS:
        mine = sorted((int(r["steps"]) / 1e3, float(r["tv_from_initial"])) for r in probs if r["condition"] == cond)
        x, y = np.array(mine).T
        ax.plot(x, y, "-o", color=COLOR[cond], linewidth=2, markersize=4, label=LABEL[cond])
        end_label(ax, x, y, f"{cond} {y[-1]:.2f}", COLOR[cond])
    ax.set_title("행동 확률이 학습 전에서 바뀐 정도\n(고정 판단 500개, 총변동 거리 평균)", fontsize=11, color=INK, loc="left")
    ax.set_xlabel("학습 판단 수 (천)", color=INK2)
    ax.set_ylim(0, 0.5)

    for ax, key, title, logy in (
        (axes[1], "g_pi_side", "정책 쪽 정책 기울기 크기\n(자르기 전, rollout마다 중앙값)", True),
        (axes[2], "clip_coef", "전체 기울기 자르기 계수\n(1 = 안 잘림, rollout마다 중앙값)", True),
    ):
        for cond in RUNS:
            x, y = per_rollout(cond, key)
            ax.plot(x, y, "-", color=COLOR[cond], linewidth=2, label=LABEL[cond])
            end_label(ax, x, y, cond, COLOR[cond], dy=LABEL_DY[key].get(cond, 0.0))
        ax.set_title(title, fontsize=11, color=INK, loc="left")
        ax.set_xlabel("학습 판단 수 (천)", color=INK2)
        if logy:
            ax.set_yscale("log")
            # 10^-2 꼴의 지수 표기는 글꼴에 빼기 기호가 없어 깨진다. 0.01처럼 쓴다.
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[2].axhline(1.0, color=INK2, linewidth=0.8, linestyle=":")
    for ax in axes:
        style(ax)
        ax.set_xlim(0, 440)
    axes[0].legend(loc="upper left", fontsize=9, frameon=False)
    fig.suptitle("추출기 분리(A·B·C)와 시간 초과 보상(D) 짧은 실험: 학습 중 정책 쪽 변화 (학습 시드 0, 40만 판단)", fontsize=13, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / "fig_dynamics.png", dpi=150)
    plt.close(fig)


def fig_validation() -> None:
    eps = rows(OUT / "val_episodes.csv")
    order = [("greedy", "greedy", ""), ("ppo@A_final_det", "A", "결정적"), ("ppo@B_final_det", "B", "결정적"),
             ("ppo@C_final_det", "C", "결정적"), ("ppo@D_final_det", "D", "결정적"), ("ppo@A_final_sample", "A", "확률대로"),
             ("ppo@B_final_sample", "B", "확률대로"), ("ppo@C_final_sample", "C", "확률대로"),
             ("ppo@D_final_sample", "D", "확률대로")]
    stats = []
    for method, cond, kind in order:
        mine = [r for r in eps if r["method"] == method]
        n = len(mine)
        succ = sum(r["outcome"] == "SUCCESS" for r in mine)
        dead = sum(r["outcome"].startswith("DEAD") for r in mine)
        tout = sum(r["outcome"] == "TIMEOUT" for r in mine)
        stats.append({"cond": cond, "name": f"{LABEL[cond] if cond != 'greedy' else 'Greedy'}" + (f" · {kind}" if kind else ""),
                      "kind": kind, "success": succ / n, "ci": wilson(succ, n), "death": dead / n, "timeout": tout / n,
                      "reward": (succ - 10 * dead) / n})
    fig, axes = plt.subplots(1, 4, figsize=(16, 5.2), sharey=True)
    y = np.arange(len(stats))[::-1]
    panels = (("success", "성공률", "{:.0%}"), ("death", "사망률", "{:.0%}"), ("timeout", "시간 초과율", "{:.0%}"),
              ("reward", "보상 근사 (성공 - 10×사망)", "{:+.2f}"))
    for ax, (key, title, fmt) in zip(axes, panels):
        for yi, s in zip(y, stats):
            v = s[key]
            sampled = s["kind"] == "확률대로"
            ax.barh(yi, v, height=0.62, color=COLOR[s["cond"]], alpha=0.5 if sampled else 1.0,
                    hatch="///" if sampled else None, edgecolor="white", linewidth=0)
            x_text = v
            if key == "success":
                lo, hi = s["ci"]
                ax.plot([lo, hi], [yi, yi], color=INK, linewidth=1)
                x_text = hi  # 숫자가 구간 선과 겹치지 않게 구간 끝 뒤에 쓴다
            ax.annotate(fmt.format(v), (x_text, yi), xytext=(4 if key != "reward" else -4, 0),
                        textcoords="offset points", va="center", ha="left" if key != "reward" else "right", fontsize=9, color=INK)
        ax.set_title(title, fontsize=11, color=INK, loc="left")
        style(ax)
        ax.grid(False, axis="y")
        if key == "reward":
            ax.set_xlim(-5.6, 0)
        else:
            ax.set_xlim(0, 0.75 if key != "timeout" else 0.3)
            ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    axes[0].set_yticks(y, [s["name"] for s in stats], fontsize=9.5, color=INK)
    fig.suptitle("검증 판 300판 (2000000~2000099, 시나리오마다 100판). 성공률 막대의 선은 95% 구간이고, 짧은 학습이라 방향만 본다",
                 fontsize=12, color=INK, x=0.01, ha="left")
    fig.text(0.01, 0.01, "보상 근사: 예전 보상(목표 +1, 사망 -10, 시간 초과 0)으로 끝의 보상만 센다. 피해 감점과 할인은 뺐다. D는 시간 초과 -10으로 학습했다. 빗금 = 확률대로 고르기.",
             fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    fig.savefig(OUT / "fig_validation.png", dpi=150)
    plt.close(fig)


def main() -> None:
    setup_font()
    fig_dynamics()
    fig_validation()
    print(f"그림 → {OUT / 'fig_dynamics.png'}, {OUT / 'fig_validation.png'}")


if __name__ == "__main__":
    main()
