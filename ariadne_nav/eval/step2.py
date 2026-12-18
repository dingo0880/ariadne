"""Step 2 결과를 만든다: 갤러리, 에피소드 GIF, 관측 디버그 그림, 무작위 에이전트 표.

실행: python -m ariadne_nav.eval.step2
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from ariadne_nav.config import load_config
from ariadne_nav.core.world import Outcome, World
from ariadne_nav.eval.runner import ORDER, Episode, outcome_rates, play_random, run_random
from ariadne_nav.viz.episode import episode_frame, save_gallery, save_gif
from ariadne_nav.viz.render import save_obs_debug

SCENARIO = "debug_minefield"
OUTPUT = Path(__file__).resolve().parents[2] / "outputs" / "step2"
# 개발 시드만 쓴다. 평가 시드(900000~)는 Step 3의 마지막 확인에만 쓴다.
GALLERY_SEEDS = tuple(range(1000, 1009))
REPORT_SEEDS = range(1000, 1100)


def pick_examples(episodes: list[Episode]) -> list[int]:
    """성공, 지뢰 사망, 원 밖 실패를 한 판씩 고른다."""
    groups = (
        (Outcome.SUCCESS,),
        (Outcome.DEAD_INSTANT,),
        (Outcome.DEAD_ZONE, Outcome.ENDED_OUTSIDE),
    )
    seeds = []
    for group in groups:
        found = next((e.seed for e in episodes if e.outcome in group), None)
        if found is not None:
            seeds.append(found)
    return seeds


def record(seed: int, out: Path) -> None:
    frames: list[np.ndarray] = []

    def on_tick(world: World) -> None:
        frames.append(episode_frame(world))

    _, env = play_random(SCENARIO, seed, on_tick=on_tick)
    frames.insert(0, frames[0])
    save_gif(frames, out / f"episode_seed{seed}.gif")

    obs, _ = _first_observation(seed)
    save_obs_debug(obs, out / f"obs_debug_seed{seed}.png")


def _first_observation(seed: int):
    from ariadne_nav.env.ariadne_env import AriadneEnv

    return AriadneEnv(SCENARIO).reset(seed=seed)


def write_summary(episodes: list[Episode], examples: list[int], out: Path) -> str:
    rates = outcome_rates(episodes)
    lines = [
        f"# Step 2 무작위 에이전트 결과 (개발 시드 {len(episodes)}개)",
        "",
        "| 결과 | 비율 |",
        "|---|---|",
    ]
    lines += [f"| {o.value} | {rates[o] * 100:.0f}% |" for o in ORDER if rates[o] > 0]
    mines = [e for e in episodes if e.outcome is Outcome.DEAD_INSTANT]
    unmapped = sum(1 for e in mines if not e.mine_on_map)
    lines += [
        "",
        f"지뢰 사망 {len(mines)}건 중 지도에 없던 지뢰 {unmapped}건.",
        f"평균 버틴 틱 {np.mean([e.ticks for e in episodes]):.1f}.",
        f"GIF 시드: {', '.join(map(str, examples))}.",
    ]
    text = "\n".join(lines) + "\n"
    (out / "summary.md").write_text(text, encoding="utf-8")
    with (out / "random_episodes.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "outcome", "ticks", "hp", "mine_on_map"])
        for e in episodes:
            writer.writerow([e.seed, e.outcome.name, e.ticks, f"{e.hp:.1f}", e.mine_on_map])
    return text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    save_gallery(load_config(SCENARIO), GALLERY_SEEDS, args.out / "gallery.png")
    episodes = run_random(SCENARIO, REPORT_SEEDS)
    examples = pick_examples(episodes)
    for seed in examples:
        record(seed, args.out)
    print(write_summary(episodes, examples, args.out))
    print(f"그림 저장: {args.out}")


if __name__ == "__main__":
    main()
