"""Step 3 결과를 만든다. 평가 시드 전부로 방법들을 같은 판에서 비교한다.

실행: python -m ariadne_nav.eval.step3
"""

from __future__ import annotations

import argparse
import copy
import time
from itertools import zip_longest
from pathlib import Path

import numpy as np

from ariadne_nav.config import load_config
from ariadne_nav.core.world import World
from ariadne_nav.eval.detour_check import run_detour_check, run_stair_check, write_detour_cache
from ariadne_nav.eval.filter_check import run_filter_check
from ariadne_nav.eval.report import (
    by_method,
    method_table,
    paired_lines,
    read_results,
    save_compare,
    write_oracle_cache,
    write_results,
)
from ariadne_nav.eval.runner import GOAL_METHODS, LABELS, SURVIVAL_METHODS, Episode, evaluate, play
from ariadne_nav.eval.seeds import TIMING_SEEDS, check_dev_seeds, eval_seeds
from ariadne_nav.viz.episode import compare_frame, panel_frame, save_gallery, save_gif

SCENARIOS = {
    "debug_minefield": "지뢰판 (원 1회 축소)",
    "debug_chain": "다단계 지뢰판 (원 3회 축소)",
    "debug_choke": "길목 지뢰판 (원 3회 축소)",
}
OUTPUT = Path(__file__).resolve().parents[2] / "outputs" / "step3"
GIF_PAIRS = (("greedy", "escape_k2"), ("center", "escape_k2"), ("greedy", "escape_v2_k2"))
GIF_COUNT = 2
GOAL_GIF_STRIDE = 6
# 큰 판은 위험 필터 점검이 오래 걸려서 일부 시드만 본다
FILTER_SEEDS = 40


def snapshot(world: World) -> World:
    """그림에 쓸 복사본. 나중 틱의 상태가 지난 프레임에 섞이지 않게 위험과 믿음을 복사한다."""
    copied = copy.copy(world)
    copied.path = list(world.path)
    copied.trail = list(world.trail)
    copied.layers = copy.deepcopy(world.layers)
    copied.visited = world.visited.copy()
    copied.explored = world.explored.copy()
    return copied


def record_compare(scenario: str, seed: int, pair: tuple[str, str], path: Path) -> None:
    runs = []
    for method in pair:
        frames: list[World] = []
        play(scenario, method, seed, on_tick=lambda w: frames.append(snapshot(w)))
        runs.append(frames)
    names = (LABELS[pair[0]], LABELS[pair[1]])
    images = []
    last = (runs[0][-1], runs[1][-1])
    for left, right in zip_longest(*runs):
        images.append(compare_frame(left or last[0], right or last[1], names))
    save_gif(images, path, ms=240)


def record_goal_compare(scenario: str, seed: int, pair: tuple[str, str], path: Path, stride: int) -> None:
    """위험이 움직이는 큰 판의 비교 GIF. 복사본 대신 틱마다 바로 그린다."""
    runs: list[list[np.ndarray]] = []
    for method in pair:
        frames: list[np.ndarray] = []

        def draw(world: World, name: str = LABELS[method]) -> None:
            if world.t % stride == 0 or world.done:
                frames.append(panel_frame(world, name))

        play(scenario, method, seed, on_tick=draw)
        runs.append(frames)
    last = (runs[0][-1], runs[1][-1])
    images = [np.hstack((a if a is not None else last[0], b if b is not None else last[1])) for a, b in zip_longest(*runs)]
    save_gif(images, path, ms=200)


def pick_compare_seeds(episodes: list[Episode], pair: tuple[str, str]) -> tuple[list[int], list[int]]:
    """뒤쪽 방법이 이긴 판과 진 판을 고른다."""
    groups = by_method(episodes)
    base = {e.seed: e.success for e in groups[pair[0]]}
    other = {e.seed: e.success for e in groups[pair[1]]}
    wins = [s for s in sorted(base) if other[s] and not base[s]]
    losses = [s for s in sorted(base) if base[s] and not other[s]]
    return wins[:GIF_COUNT], losses[:GIF_COUNT]


def run_scenario(
    scenario: str,
    name: str,
    workers: int | None,
    out: Path,
    gifs: bool,
    reuse: bool = False,
    methods: tuple[str, ...] | None = None,
    seeds: range | None = None,
    checks: bool = True,
) -> list[str]:
    """reuse면 저장된 평가 결과를 읽어서 뒤쪽 보고만 다시 만든다.

    checks를 끄면 위험 필터 점검과 길 막기 검사를 건너뛴다. 판이 같으면 결과도 같기 때문이다.
    """
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(scenario)
    seeds = seeds if seeds is not None else eval_seeds(cfg)
    started = time.perf_counter()
    goal_board = cfg["mode"] == "goal"
    methods = methods or (GOAL_METHODS if goal_board else SURVIVAL_METHODS)
    saved = out / "results.csv"
    if reuse and saved.exists():
        episodes = read_results(saved)
    else:
        episodes = evaluate(scenario, methods, seeds, None, workers)
    elapsed = time.perf_counter() - started

    write_results(episodes, out / "results.csv")
    solvable = write_oracle_cache(episodes, out / "oracle_cache.csv")
    save_compare(episodes, out / "compare.png", f"{name}: 시험 판 {len(seeds)}개")
    save_gallery(cfg, list(seeds)[:9], out / "gallery.png", solvable)

    picks = []
    for pair in GIF_PAIRS:
        if not set(pair) <= set(methods):
            continue
        wins, losses = pick_compare_seeds(episodes, pair)
        picks.append(f"{LABELS[pair[1]]} vs {LABELS[pair[0]]}: 이긴 판 {wins}, 진 판 {losses}")
        if gifs:
            for seed in wins:
                target = out / f"{pair[1]}_beats_{pair[0]}_seed{seed}.gif"
                if goal_board:
                    record_goal_compare(scenario, seed, pair, target, GOAL_GIF_STRIDE)
                else:
                    record_compare(scenario, seed, pair, target)
            for seed in losses:
                target = out / f"{pair[0]}_beats_{pair[1]}_seed{seed}.gif"
                if goal_board:
                    record_goal_compare(scenario, seed, pair, target, GOAL_GIF_STRIDE)
                else:
                    record_compare(scenario, seed, pair, target)

    tested = run_filter_check(scenario, seeds[: FILTER_SEEDS if goal_board else len(seeds)], workers) if checks else []
    decisions = sum(c.decisions for c in tested)
    blocked = sum(c.blocked for c in tested)
    blocked_maps = sum(c.blocked > 0 for c in tested)
    fallback_maps = sum(c.fallbacks > 0 for c in tested)

    lines = [
        f"## {name}",
        "",
        f"평가 시드 {seeds[0]}~{seeds[-1]}, {len(seeds)}개. 신이 살 수 있는 판 {sum(solvable.values())}개 ({sum(solvable.values()) / len(seeds):.1%}).",
        "",
        *method_table(episodes),
        "",
        *paired_lines(episodes),
        "",
        *(
            [
                f"위험 필터 점검 (Greedy): 판단 {decisions}번 중 {blocked}번, 판 {len(tested)}개 중 {blocked_maps}개에서 필터가 살 길을 막았다.",
                f"후보가 전부 걸러져 가장 덜 위험한 후보 하나만 남긴 판은 {fallback_maps}개다.",
                "",
            ]
            if checks
            else []
        ),
        *[f"GIF {text}." for text in picks],
        f"평가에 걸린 시간 {elapsed:.0f}초.",
        "",
    ]
    if goal_board and checks:
        detours = run_detour_check(scenario, seeds, workers)
        write_detour_cache(detours, out / "detour_cache.csv")
        lines.insert(3, f"신의 길 가운데를 막아도 다른 길을 찾은 판 {sum(detours.values())}개 ({sum(detours.values()) / len(seeds):.1%}).\n")
        if cfg["board"].get("generator") == "building":
            # 건물은 출발·목표 방의 문이 하나뿐이라 위 검사가 그 문을 막는다. 층 사이의 고를 길은 계단으로 본다
            stairs = run_stair_check(scenario, seeds, workers)
            used = [v for v in stairs.values() if v is not None]
            lines.insert(4, f"신이 쓴 계단실을 막아도 다른 길을 찾은 판 {sum(used)}개 (계단을 쓴 판 {len(used)}개 중 {sum(used) / max(len(used), 1):.1%}).\n")
    if "spawn" in cfg:
        # 판을 한꺼번에 들고 있으면 256칸 판 200개가 5GB를 넘는다
        tries = [(w.spawn_tries, w.rerolls) for w in (World(cfg, int(s)) for s in seeds)]
        first = sum(spawned == 1 and rerolls == 0 for spawned, rerolls in tries)
        rerolled = sum(rerolls > 0 for _, rerolls in tries)
        lines.insert(3, f"첫 출발 후보로 신이 살 수 있던 판 {first}개 ({first / len(seeds):.1%}), 판을 다시 만든 시드 {rerolled}개.\n")
    return lines


def timing(workers_note: str) -> list[str]:
    """같은 규칙으로 판만 64×64로 키워서 한 판당 시간을 잰다."""
    over = {"board": {"size": 64}, "zone": {"wait_ticks": 32, "shrink_ticks": 32}, "max_ticks": 64}
    cfg = load_config("debug_minefield", over)
    check_dev_seeds(TIMING_SEEDS, cfg)
    lines = ["## 64×64 판 속도", "", "| 방법 | 한 판 | 판단 1회 |", "|---|---|---|"]
    for method in ("greedy", "escape_k1", "escape_k2", "oracle"):
        start = time.perf_counter()
        episodes = evaluate("debug_minefield", (method,), TIMING_SEEDS, over, workers=1, judge=False)
        per_episode = (time.perf_counter() - start) / len(episodes) * 1e3
        decide = np.mean([e.decide_ms for e in episodes])
        lines.append(f"| {LABELS[method]} | {per_episode:.0f}ms | {decide:.1f}ms |")
    lines += ["", workers_note, ""]
    return lines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=sorted(SCENARIOS), default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--no-gif", action="store_true")
    parser.add_argument("--no-timing", action="store_true")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    chosen = [args.scenario] if args.scenario else list(SCENARIOS)
    text = ["# Step 3 결과", ""]
    for scenario in chosen:
        text += run_scenario(scenario, SCENARIOS[scenario], args.workers, args.out / scenario, not args.no_gif)
    if not args.no_timing:
        text += timing("한 프로세스로 잰 값이다.")
    report = "\n".join(text)
    (args.out / "summary.md").write_text(report, encoding="utf-8")
    print(report)
    print(f"결과 저장: {args.out}")


if __name__ == "__main__":
    main()
