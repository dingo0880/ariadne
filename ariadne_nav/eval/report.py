"""평가 결과를 표와 그림으로 정리한다."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

from ariadne_nav.core.world import Outcome
from ariadne_nav.eval.runner import ALL_METHODS as METHODS, LABELS, ORDER, Episode
from ariadne_nav.viz.render import FRAME, INK, INK_SOFT, PAPER, setup_font

BAR = "#2a78d6"


def wilson(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """성공률의 95% 신뢰구간."""
    if total == 0:
        return 0.0, 0.0
    p = successes / total
    denom = 1.0 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    spread = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return float(max(0.0, centre - spread)), float(min(1.0, centre + spread))


@dataclass
class Paired:
    """같은 판에서 두 방법을 비교한 결과. first가 낫고 second가 못한 판 수를 센다."""

    wins: int
    losses: int
    total: int

    @property
    def difference(self) -> float:
        return (self.wins - self.losses) / self.total

    @property
    def interval(self) -> tuple[float, float]:
        n = self.total
        d = self.difference
        se = np.sqrt(max(self.wins + self.losses - n * d * d, 0.0)) / n
        return d - 1.96 * se, d + 1.96 * se

    @property
    def p_value(self) -> float:
        """맥니마 정확 검정. 결과가 갈린 판만 본다."""
        discordant = self.wins + self.losses
        if discordant == 0:
            return 1.0
        return float(binomtest(self.wins, discordant, 0.5).pvalue)


def paired(first: list[Episode], second: list[Episode], key=lambda e: e.success) -> Paired:
    a = {e.seed: key(e) for e in first}
    b = {e.seed: key(e) for e in second}
    seeds = sorted(a)
    if sorted(b) != seeds:
        raise ValueError("두 방법의 시드가 다릅니다")
    wins = sum(a[s] and not b[s] for s in seeds)
    losses = sum(b[s] and not a[s] for s in seeds)
    return Paired(wins, losses, len(seeds))


def by_method(episodes: list[Episode]) -> dict[str, list[Episode]]:
    groups: dict[str, list[Episode]] = {}
    for e in episodes:
        groups.setdefault(e.method, []).append(e)
    return groups


def write_results(episodes: list[Episode], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "seed", "outcome", "ticks", "hp", "mine_on_map", "dead_tick", "decide_ms", "decisions", "killer"])
        for e in sorted(episodes, key=lambda x: (METHODS.index(x.method), x.seed)):
            writer.writerow([e.method, e.seed, e.outcome.name, e.ticks, f"{e.hp:.1f}", e.mine_on_map, e.dead_tick, f"{e.decide_ms:.3f}", e.decisions, e.killer])


def read_results(path: Path) -> list[Episode]:
    """write_results로 저장한 결과를 다시 읽는다."""
    episodes = []
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            on_map = {"True": True, "False": False}.get(row["mine_on_map"])
            dead = int(row["dead_tick"]) if row["dead_tick"] else None
            episodes.append(
                Episode(
                    int(row["seed"]), Outcome[row["outcome"]], int(row["ticks"]), float(row["hp"]), on_map,
                    row["method"], dead, float(row["decide_ms"]), int(row["decisions"]), row.get("killer") or None,
                )
            )
    return episodes


def write_oracle_cache(episodes: list[Episode], path: Path) -> dict[int, bool]:
    solvable = {e.seed: e.success for e in episodes if e.method == "oracle"}
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "oracle_solvable"])
        for seed, value in sorted(solvable.items()):
            writer.writerow([seed, value])
    return solvable


def method_table(episodes: list[Episode]) -> list[str]:
    groups = by_method(episodes)
    oracle_rate = np.mean([e.success for e in groups["oracle"]])
    goal_board = "center" not in groups
    if goal_board:
        head, columns = "지뢰 사망 | 적·드론·포격 사망 | 누적 피해 사망 | 시간 초과", (
            Outcome.DEAD_INSTANT, Outcome.DEAD_LETHAL, Outcome.DEAD_HAZARD, Outcome.TIMEOUT,
        )
    else:
        head, columns = "지뢰 사망 | 원 밖 사망 | 원 밖 끝남", (Outcome.DEAD_INSTANT, Outcome.DEAD_ZONE, Outcome.ENDED_OUTSIDE)
    lines = [
        f"| 방법 | 성공률 (95% 구간) | 신 대비 | 막다른 상태 | {head} | 판단 1회 |",
        "|" + "---|" * (5 + len(columns)),
    ]
    for method in METHODS:
        group = groups.get(method)
        if not group:
            continue
        n = len(group)
        wins = sum(e.success for e in group)
        low, high = wilson(wins, n)
        share = lambda o: sum(e.outcome is o for e in group) / n
        dead = sum(e.dead_end for e in group) / n
        ms = np.mean([e.decide_ms for e in group])
        cells = " | ".join(f"{share(o):.1%}" for o in columns)
        lines.append(
            f"| {LABELS[method]} | {wins / n:.1%} ({low:.1%}~{high:.1%}) | {wins / n / oracle_rate:.1%} | {dead:.1%} "
            f"| {cells} | {ms:.2f}ms |"
        )
    return lines


def paired_lines(episodes: list[Episode]) -> list[str]:
    groups = by_method(episodes)
    lines = ["| 비교 | 지표 | 앞쪽이 나은 판 | 뒤쪽이 나은 판 | 차이 (95% 구간) | p |", "|---|---|---|---|---|---|"]
    pairs = (
        ("escape_k1", "greedy"),
        ("escape_k2", "greedy"),
        ("escape_k2", "center"),
        ("escape_k2", "escape_k1"),
        ("escape_v2_k1", "greedy"),
        ("escape_v2_k2", "greedy"),
        ("escape_v2_k2", "escape_k2"),
        ("oracle", "escape_k2"),
    )
    for first, second in pairs:
        if first not in groups or second not in groups:
            continue
        result = paired(groups[first], groups[second])
        low, high = result.interval
        lines.append(
            f"| {LABELS[first]} vs {LABELS[second]} | 성공 | {result.wins} | {result.losses} "
            f"| {result.difference:+.1%} ({low:+.1%}~{high:+.1%}) | {result.p_value:.3f} |"
        )
    for first, second in pairs[:-1]:
        if first not in groups or second not in groups:
            continue
        # 막다른 상태는 적을수록 좋으니 빠지지 않은 쪽을 나은 판으로 센다
        result = paired(groups[first], groups[second], key=lambda e: not e.dead_end)
        low, high = result.interval
        lines.append(
            f"| {LABELS[first]} vs {LABELS[second]} | 막다른 상태 회피 | {result.wins} | {result.losses} "
            f"| {result.difference:+.1%} ({low:+.1%}~{high:+.1%}) | {result.p_value:.3f} |"
        )
    return lines


def save_compare(episodes: list[Episode], path: Path, title: str) -> None:
    """방법별 성공률과 막다른 상태 비율을 나란히 그린다. 오차 막대는 95% 구간이다."""
    setup_font()
    groups = by_method(episodes)
    names = [m for m in METHODS if m in groups]
    y = np.arange(len(names))[::-1]
    panels = (
        ("성공률", lambda e: e.success),
        ("막다른 상태에 빠진 비율", lambda e: e.dead_end),
    )
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.5), dpi=150, sharey=True)
    for ax, (name, key) in zip(axes, panels):
        rates, lows, highs = [], [], []
        for method in names:
            group = groups[method]
            hits = sum(bool(key(e)) for e in group)
            low, high = wilson(hits, len(group))
            rates.append(hits / len(group))
            lows.append(max(hits / len(group) - low, 0.0))
            highs.append(max(high - hits / len(group), 0.0))
        ax.barh(y, rates, height=0.42, color=BAR, zorder=2)
        ax.errorbar(rates, y, xerr=[lows, highs], fmt="none", ecolor=INK_SOFT, elinewidth=1.1, capsize=3, zorder=3)
        for row, rate, high in zip(y, rates, highs):
            ax.text(rate + high + 0.015, row, f"{rate:.1%}", va="center", fontsize=9, color=INK)
        ax.set_title(name, loc="left", fontsize=11, fontweight="bold", color=INK)
        ax.set_xlim(0.0, 1.14)
        ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"], fontsize=8.5, color=INK_SOFT)
        ax.grid(axis="x", color=FRAME, linewidth=0.7, zorder=0)
        ax.tick_params(length=0)
        ax.set_facecolor(PAPER)
        for side in ("top", "right", "bottom"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color(FRAME)
    axes[0].set_yticks(y, [LABELS[m] for m in names], fontsize=9.5, color=INK)
    fig.suptitle(title, x=0.012, ha="left", fontsize=12.5, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path)
    plt.close(fig)


__all__ = [
    "ORDER", "Paired", "by_method", "method_table", "paired", "paired_lines", "read_results",
    "save_compare", "wilson", "write_oracle_cache", "write_results",
]
