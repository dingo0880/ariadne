"""갤러리와 에피소드 GIF."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from ariadne_nav.core.world import World
from ariadne_nav.viz.render import INK_SOFT, draw_view, setup_font


def save_gallery(
    cfg: dict[str, Any],
    seeds: Sequence[int],
    path: Path,
    solvable: Mapping[int, bool] | None = None,
) -> None:
    """시드 9개의 신 보기를 3×3으로 그린다. solvable이 있으면 신이 살 수 있는지 표시한다."""
    setup_font()
    cols = 3
    rows = int(np.ceil(len(seeds) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.3, rows * 3.45 + 0.5), dpi=140, squeeze=False)
    handles: list = []
    for ax, seed in zip(axes.ravel(), seeds):
        handles = draw_view(ax, World(cfg, int(seed)), "oracle", legend=False)
        ax.set_title(f"시드 {seed}", loc="left", fontsize=10, fontweight="bold")
        if solvable is not None:
            mark = "○ 신이 살 수 있음" if solvable[int(seed)] else "× 신도 못 삶"
            ax.set_title(mark, loc="right", fontsize=8.5, color=INK_SOFT)
    for ax in axes.ravel()[len(seeds) :]:
        ax.axis("off")
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=8.5, frameon=False, labelcolor=INK_SOFT)
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def _canvas_rgb(fig) -> np.ndarray:
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()


def _frame(panels: Sequence[tuple[World, str, str]], title: str) -> np.ndarray:
    setup_font()
    fig, axes = plt.subplots(1, len(panels), figsize=(5.0 * len(panels), 6.0), dpi=100, squeeze=False)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.87, bottom=0.12, wspace=0.05)
    for i, (ax, (world, view, name)) in enumerate(zip(axes[0], panels)):
        handles = draw_view(ax, world, view, legend=False)
        ax.set_title(name, loc="left", fontsize=11, fontweight="bold")
        ax.set_title(world.outcome.value if world.done else f"체력 {world.hp:.0f}", loc="right", fontsize=9.5, color=INK_SOFT)
        centre = (i + 0.5) / len(panels)
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(centre, 0.0), ncol=3, fontsize=8, frameon=False, labelcolor=INK_SOFT)
    fig.suptitle(title, fontsize=12, fontweight="bold", y=0.965)
    rgb = _canvas_rgb(fig)
    plt.close(fig)
    return rgb


def episode_frame(world: World) -> np.ndarray:
    """신 보기와 에이전트 보기를 나란히 그린 프레임 하나."""
    panels = ((world, "oracle", "신 보기"), (world, "agent", "에이전트 보기"))
    return _frame(panels, f"시드 {world.seed}  ·  {world.t}틱")


def compare_frame(left: World, right: World, names: tuple[str, str]) -> np.ndarray:
    """같은 판을 두 방법이 어떻게 지나가는지 나란히 그린다."""
    panels = ((left, "oracle", names[0]), (right, "oracle", names[1]))
    return _frame(panels, f"같은 판, 같은 지뢰  ·  시드 {left.seed}  ·  {max(left.t, right.t)}틱")


def panel_frame(world: World, name: str) -> np.ndarray:
    """신 보기 패널 하나. 위험이 움직이는 판은 틱마다 바로 그려 둔다."""
    return _frame(((world, "oracle", name),), f"시드 {world.seed}  ·  {world.t}틱")


def save_gif(frames: Sequence[np.ndarray], path: Path, ms: int = 320, hold_ms: int = 2000) -> None:
    images = [Image.fromarray(f).convert("P", palette=Image.Palette.ADAPTIVE, colors=256) for f in frames]
    durations = [ms] * (len(images) - 1) + [hold_ms]
    images[0].save(path, save_all=True, append_images=images[1:], duration=durations, loop=0, optimize=True)
