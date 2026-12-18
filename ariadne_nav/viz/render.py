"""세 가지 보기(terrain / oracle / agent)와 관측 디버그 그림.

지형 그림은 칸을 키운 뒤 해안선과 숲 가장자리를 둥글게 다듬어 그린다. 그림일 뿐이고
칸 단위 판정은 바뀌지 않는다. 한 판에 한 번만 만들어 두고 다시 쓴다.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager, patheffects
from matplotlib.colors import LightSource, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, PathPatch
from matplotlib.path import Path as MplPath
from scipy.ndimage import distance_transform_edt, gaussian_filter, zoom

from ariadne_nav.core.board import Board, Terrain
from ariadne_nav.core.safezone import CircleShrinkSchedule
from ariadne_nav.core.world import World
from ariadne_nav.env.observation import CHANNELS
from ariadne_nav.hazards.layers import BlockLayer, FieldLayer, PointLayer
from ariadne_nav.hazards.threats import AttackDroneLayer, CollapseLayer, EnemyLayer, ReconDroneLayer, ShellingLayer, ThreatLayer

PAPER = "#F7F3EA"
INK = "#2F2D2A"
INK_SOFT = "#6E695F"
FRAME = "#CFC8B8"

LAND_RAMP = ((0.0, "#DCE9C2"), (0.4, "#C9DDA8"), (0.72, "#DCD3A8"), (1.0, "#CDB593"))
WATER_SHALLOW = "#A5D5E6"
WATER_DEEP = "#5FA6CF"
SHORE = "#EFF7F6"
FOREST_DARK = "#4C8560"
FOREST_MID = "#6FA374"
FOREST_LIGHT = "#9AC48D"
ROAD = "#F4EBD3"
ROAD_EDGE = "#B8A27C"
FLOOR = "#BDB9AE"
WALL = "#3A3A38"
DOOR = "#C08A3E"
STAIRS = "#9FE1CB"

AGENT_COLOR = "#534AB7"
POINT_COLOR = "#D8432F"
PRIOR_COLOR = "#FFD86B"
GOAL_COLOR = "#F2C230"
ENEMY_COLOR = "#B4231A"
DRONE_COLOR = "#1F2A44"
RUBBLE_COLOR = "#8A5A3C"
COLLAPSE_COLOR = "#6B4E9B"
OUTSIDE_TINT = "#2E3A8C"
# 첫 번째 퍼짐형은 보라, 두 번째는 주황 순서로 쓴다
FIELD_COLORS = ("#8E5BD0", "#E8622C", "#3A7BD5", "#2FA8A0")

_font_ready = False


def setup_font() -> None:
    global _font_ready
    if _font_ready:
        return
    # 얇은 굵기만 설치된 폰트는 글자가 흐려서 건너뛴다
    regular = {
        f.name
        for f in font_manager.fontManager.ttflist
        if f.weight in (400, 500, "normal", "regular", "book", "medium")
    }
    for name in ("Noto Sans KR", "Noto Sans CJK KR", "Malgun Gothic"):
        if name in regular:
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.facecolor"] = PAPER
    plt.rcParams["savefig.facecolor"] = PAPER
    plt.rcParams["text.color"] = INK
    _font_ready = True


# 지형 그림 --------------------------------------------------------------------


def _ramp(t: np.ndarray, stops) -> np.ndarray:
    xs = [x for x, _ in stops]
    colors = np.array([to_rgb(c) for _, c in stops])
    return np.stack([np.interp(t, xs, colors[:, i]) for i in range(3)], axis=-1)


def _mix(rgb: np.ndarray, color, alpha: np.ndarray) -> np.ndarray:
    a = np.clip(alpha, 0.0, 1.0)[..., None]
    return rgb * (1.0 - a) + np.asarray(color, dtype=float) * a


def _soft(mask: np.ndarray, scale: int, sigma: float = 0.42) -> np.ndarray:
    """칸 마스크를 키워서 가장자리를 둥글게 만든다. 0.5가 경계다."""
    big = np.kron(mask.astype(np.float32), np.ones((scale, scale), dtype=np.float32))
    return gaussian_filter(big, sigma * scale, mode="nearest")


def _edge(soft: np.ndarray, sharp: float = 7.0) -> np.ndarray:
    return np.clip((soft - 0.5) * sharp + 0.5, 0.0, 1.0)


def _texture(shape: tuple[int, int], sigma: float, rng: np.random.Generator) -> np.ndarray:
    noise = gaussian_filter(rng.random(shape, dtype=np.float32), sigma, mode="wrap")
    return (noise - noise.mean()) / (noise.std() + 1e-6)


def _contours(height: np.ndarray, step: float, pixel_m: float) -> np.ndarray:
    """등고선을 그림에 바로 새긴다. 1이면 선 위다."""
    gy, gx = np.gradient(height, pixel_m)
    slope = np.hypot(gy, gx) + 1e-6
    frac = height / step
    distance = np.abs(frac - np.rint(frac)) * step / slope / pixel_m
    return np.clip(1.2 - distance, 0.0, 1.0)


# 건물 그림 -----------------------------------------------------------------------

ROOM_COLORS = ("#D9C3A0", "#C9D3D9", "#D7CFC0", "#B9C7A8", "#D4B8A8", "#C3BBD6")
HALL_COLOR = "#E0D6C3"
PLASTER = "#E8E2D4"
WALL_LINE = "#3A3A38"
WINDOW_COLOR = "#7FB8D8"
LOW_FURNITURE_COLOR = "#A57C55"
TALL_FURNITURE_COLOR = "#5E4B3A"
YARD_COLOR = "#C5D9A4"


def _template(s: int, rows: tuple[float, float], cols: tuple[float, float]) -> np.ndarray:
    out = np.zeros((s, s), dtype=bool)
    out[int(round(rows[0] * s)) : int(round(rows[1] * s)), int(round(cols[0] * s)) : int(round(cols[1] * s))] = True
    return out


def _neighbours(mask: np.ndarray) -> dict[str, np.ndarray]:
    """칸마다 위·아래·왼쪽·오른쪽 칸이 mask인지."""
    out = {k: np.zeros_like(mask) for k in "NSWE"}
    out["N"][1:, :] = mask[:-1, :]
    out["S"][:-1, :] = mask[1:, :]
    out["W"][:, 1:] = mask[:, :-1]
    out["E"][:, :-1] = mask[:, 1:]
    return out


def _bands(cells: np.ndarray, link: np.ndarray, s: int, width: float) -> np.ndarray:
    """칸 가운데를 지나는 얇은 띠. 이웃한 link 칸 쪽으로 팔을 뻗는다. 벽, 문, 창문을 얇게 그린다."""
    a, b = (1.0 - width) / 2.0, (1.0 + width) / 2.0
    near = _neighbours(link)
    big = np.kron(cells, _template(s, (a, b), (a, b))).astype(bool)
    for key, rows, cols in (("N", (0.0, b), (a, b)), ("S", (a, 1.0), (a, b)), ("W", (a, b), (0.0, b)), ("E", (a, b), (a, 1.0))):
        big |= np.kron(cells & near[key], _template(s, rows, cols)).astype(bool)
    return big


def _pieces(cells: np.ndarray, s: int, inset: float) -> np.ndarray:
    """여러 칸 가구를 한 덩어리로 그린다. 같은 가구가 아닌 쪽만 안으로 들인다."""
    big = np.kron(cells, np.ones((s, s))).astype(bool)
    near = _neighbours(cells)
    for key, rows, cols in (("N", (0.0, inset), (0.0, 1.0)), ("S", (1.0 - inset, 1.0), (0.0, 1.0)),
                            ("W", (0.0, 1.0), (0.0, inset)), ("E", (0.0, 1.0), (1.0 - inset, 1.0))):
        big &= ~np.kron(cells & ~near[key], _template(s, rows, cols)).astype(bool)
    return big


def building_art(board: Board) -> np.ndarray:
    """건물 판의 탑뷰 그림. 벽은 얇게, 방마다 바닥색을 다르게, 가구와 창문을 그린다."""
    plan = board.floors
    h, w = board.shape
    s = int(np.clip(np.ceil(1600 / max(h, w)), 8, 16))
    t = board.terrain
    rng = np.random.default_rng(h * 1000 + w)

    color = np.zeros((h, w, 3))
    color[:] = to_rgb(PAPER)
    rooms = plan.rooms if plan.rooms is not None else np.zeros((h, w), dtype=np.int64)
    inside = np.isin(t, (int(Terrain.FLOOR), int(Terrain.STAIRS), int(Terrain.LOW_FURNITURE), int(Terrain.TALL_FURNITURE), int(Terrain.DOOR)))
    # 가구와 문 칸은 바로 옆 방의 바닥색을 쓴다
    label = rooms.copy()
    for _ in range(3):
        grow = ndimage_grey(label)
        fill = (label == 0) & np.isin(t, (int(Terrain.LOW_FURNITURE), int(Terrain.TALL_FURNITURE)))
        label[fill] = grow[fill]
    palette = np.array([to_rgb(c) for c in ROOM_COLORS])
    has_room = label > 0
    color[has_room] = palette[(label[has_room] * 7 + plan.floor_of[has_room]) % len(palette)]
    hall = inside & ~has_room
    color[hall] = to_rgb(HALL_COLOR)
    color[t == int(Terrain.STAIRS)] = to_rgb(STAIRS)
    wallish = np.isin(t, (int(Terrain.WALL), int(Terrain.DOOR), int(Terrain.WINDOW)))
    color[wallish] = to_rgb(PLASTER)
    color[t == int(Terrain.GRASS)] = to_rgb(YARD_COLOR)

    rgb = np.kron(color, np.ones((s, s, 1)))
    shade = 0.035 * np.clip(_texture(rgb.shape[:2], s * 0.6, rng), -1.5, 1.5)
    rgb = np.clip(rgb * (1.0 + shade[..., None]), 0.0, 1.0)
    # 계단 디딤판
    steps = np.kron(t == int(Terrain.STAIRS), np.ones((s, s))).astype(bool)
    stripes = np.zeros(rgb.shape[:2], dtype=bool)
    stripes[:: max(2, s // 4), :] = True
    rgb = _mix(rgb, to_rgb("#5E9F8A"), 0.55 * (steps & stripes))

    for kind, tint, inset in ((Terrain.LOW_FURNITURE, LOW_FURNITURE_COLOR, 0.14), (Terrain.TALL_FURNITURE, TALL_FURNITURE_COLOR, 0.06)):
        piece = _pieces(t == int(kind), s, inset)
        edge = piece & ~binary_erosion_px(piece)
        rgb[piece] = to_rgb(tint)
        rgb[edge] = np.array(to_rgb(tint)) * 0.7

    walls = _bands(t == int(Terrain.WALL), wallish, s, 0.5)
    doors = _bands(t == int(Terrain.DOOR), wallish, s, 0.28)
    windows = _bands(t == int(Terrain.WINDOW), wallish, s, 0.32)
    rgb[walls] = to_rgb(WALL_LINE)
    rgb[windows] = to_rgb(WINDOW_COLOR)
    rgb[windows & ~binary_erosion_px(windows)] = to_rgb("#2F5C78")
    rgb[doors] = to_rgb(DOOR)
    return (np.clip(rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def ndimage_grey(label: np.ndarray) -> np.ndarray:
    from scipy.ndimage import grey_dilation

    return grey_dilation(label, size=(3, 3))


def binary_erosion_px(mask: np.ndarray) -> np.ndarray:
    from scipy.ndimage import binary_erosion

    return binary_erosion(mask, iterations=1, border_value=0)


def terrain_art(board: Board) -> np.ndarray:
    cached = board.__dict__.get("_art")
    if cached is not None:
        return cached
    if board.floors is not None:
        art = building_art(board)
        board.__dict__["_art"] = art
        return art

    h, w = board.shape
    scale = max(2, min(12, int(np.ceil(760 / max(h, w)))))
    rng = np.random.default_rng(h * 1000 + w)
    pixel_m = board.cell_m / scale

    height = zoom(board.height_m.astype(np.float64), scale, order=3, mode="nearest", grid_mode=True)
    span = max(float(height.max() - height.min()), 1.0)
    rgb = _ramp((height - height.min()) / span, LAND_RAMP)
    shade = LightSource(azdeg=315, altdeg=48).hillshade(height, vert_exag=2.5, dx=pixel_m, dy=pixel_m)
    rgb = np.clip(rgb * (1.0 + 0.32 * (shade - shade.mean()))[..., None], 0.0, 1.0)
    rgb = _mix(rgb, to_rgb("#FFFFFF"), 0.05 + 0.05 * np.clip(_texture(height.shape, scale * 0.9, rng), -1, 1))

    step = max(2.0, float(np.ceil(span / 6.0)))
    rgb = _mix(rgb, to_rgb("#8C7A5B"), 0.26 * _contours(height, step, pixel_m))

    forest = _soft(board.terrain == int(Terrain.FOREST), scale)
    if (forest > 0.5).any():
        # 숲 그림자를 오른쪽 아래로 살짝 드리운다
        shift = max(1, scale // 3)
        shadow = np.zeros_like(forest)
        shadow[shift:, shift:] = _edge(forest)[:-shift, :-shift]
        rgb = _mix(rgb, to_rgb("#3F5B3E"), 0.22 * shadow)
        tone = _texture(height.shape, max(1.6, scale * 0.22), rng) + 0.7 * _texture(height.shape, max(3.5, scale * 0.55), rng)
        canopy = _ramp(np.clip(0.5 + tone * 0.28, 0.0, 1.0), ((0.0, FOREST_DARK), (0.55, FOREST_MID), (1.0, FOREST_LIGHT)))
        alpha = _edge(forest)[..., None]
        rgb = rgb * (1.0 - alpha) + canopy * alpha

    water = _soft(board.terrain == int(Terrain.WATER), scale)
    if (water > 0.5).any():
        depth = distance_transform_edt(water > 0.5) / scale
        deep = np.clip(depth / max(2.5, depth.max() * 0.6), 0.0, 1.0)
        sea = _ramp(deep, ((0.0, WATER_SHALLOW), (1.0, WATER_DEEP)))
        ripple = np.clip(_texture(height.shape, scale * 0.5, rng), -1.5, 1.5) * 0.012
        alpha = _edge(water)[..., None]
        rgb = rgb * (1.0 - alpha) + np.clip(sea + ripple[..., None], 0, 1) * alpha
        # 물가의 밝은 띠
        rgb = _mix(rgb, to_rgb(SHORE), 0.75 * np.clip(1.0 - np.abs(depth - 0.10) / 0.10, 0.0, 1.0) * (water > 0.5))

    road = _soft(np.isin(board.terrain, (int(Terrain.ROAD), int(Terrain.ALLEY))), scale, 0.3)
    if (road > 0.5).any():
        rgb = _mix(rgb, to_rgb(ROAD_EDGE), _edge(road + 0.22))
        rgb = _mix(rgb, to_rgb(ROAD), _edge(road))

    for kind, color in ((Terrain.FLOOR, FLOOR), (Terrain.WALL, WALL), (Terrain.DOOR, DOOR), (Terrain.STAIRS, STAIRS)):
        mask = board.terrain == int(kind)
        if mask.any():
            rgb = _mix(rgb, to_rgb(color), np.kron(mask.astype(np.float32), np.ones((scale, scale))))

    if max(h, w) <= 48:
        # 작은 판은 칸이 보이도록 아주 옅은 격자를 넣는다
        lines = np.zeros(height.shape, dtype=np.float32)
        lines[::scale, :] = 1.0
        lines[:, ::scale] = 1.0
        rgb = _mix(rgb, to_rgb("#FFFFFF"), 0.09 * lines)

    art = (np.clip(rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    board.__dict__["_art"] = art
    return art


# 그리기 ------------------------------------------------------------------------


def _extent(board: Board) -> tuple[float, float, float, float]:
    h, w = board.shape
    return (-0.5, w - 0.5, h - 0.5, -0.5)


def _overlay(ax, values: np.ndarray, color: str, board: Board, max_alpha: float = 0.72) -> None:
    """농도가 0보다 크면 다 보이게, 투명도는 농도에 비례하게 그린다."""
    if not (values > 0).any():
        return
    rgba = np.zeros((*values.shape, 4))
    rgba[..., :3] = to_rgb(color)
    rgba[..., 3] = np.where(values > 0, 0.12 + (max_alpha - 0.12) * np.clip(values, 0.0, 1.0), 0.0)
    ax.imshow(rgba, interpolation="bilinear", extent=_extent(board), zorder=2)


def _mark_size(board: Board) -> float:
    return float(np.clip(5200.0 / max(board.shape), 12.0, 150.0))


def _mark_mines(ax, mask: np.ndarray, board: Board) -> None:
    rr, cc = np.nonzero(mask)
    if rr.size:
        ax.scatter(cc, rr, marker="X", s=_mark_size(board), c=POINT_COLOR, edgecolors="white", linewidths=0.8, zorder=5)


def _mark_prior(ax, prior: np.ndarray, board: Board) -> None:
    rr, cc = np.nonzero(prior)
    if rr.size:
        ax.scatter(cc, rr, marker="o", s=_mark_size(board) * 2.2, facecolors="none", edgecolors=PRIOR_COLOR, linewidths=1.5, zorder=4)


def _mark_rubble(ax, mask: np.ndarray, board: Board) -> None:
    rr, cc = np.nonzero(mask)
    if rr.size:
        ax.scatter(cc, rr, marker="s", s=_mark_size(board) * 0.7, c=RUBBLE_COLOR, edgecolors="white", linewidths=0.5, zorder=5)


def _rubble_handle(label: str) -> Line2D:
    return Line2D([], [], marker="s", markersize=7, color=RUBBLE_COLOR, markeredgecolor="white", linestyle="", label=label)


def _hole_path(board: Board, cy: float, cx: float, r: float) -> MplPath:
    h, w = board.shape
    box = MplPath(
        [(-0.5, -0.5), (-0.5, h - 0.5), (w - 0.5, h - 0.5), (w - 0.5, -0.5), (-0.5, -0.5)],
        [MplPath.MOVETO, MplPath.LINETO, MplPath.LINETO, MplPath.LINETO, MplPath.CLOSEPOLY],
    )
    ring = MplPath.circle((cx, cy), r)
    return MplPath.make_compound_path(box, ring)


def _draw_zone(ax, world: World) -> None:
    zone = world.zone
    halo = [patheffects.withStroke(linewidth=3.2, foreground=(0, 0, 0, 0.22))]
    if isinstance(zone, CircleShrinkSchedule):
        now = zone.circle_now(world.t)
        nxt = zone.circle_next(world.t)
        ax.add_patch(PathPatch(_hole_path(world.board, now.cy, now.cx, now.r), facecolor=OUTSIDE_TINT, alpha=0.2, linewidth=0, zorder=3))
        solid = Circle((now.cx, now.cy), now.r, fill=False, edgecolor="white", linewidth=1.9, zorder=4)
        solid.set_path_effects(halo)
        ax.add_patch(solid)
        if nxt != now:
            ax.add_patch(Circle((nxt.cx, nxt.cy), nxt.r, fill=False, edgecolor="white", linewidth=1.5, linestyle=(0, (5, 3)), zorder=4))
        return
    for mask, style in ((zone.current_mask(world.t), "solid"), (zone.next_mask(world.t), "dashed")):
        if not mask.all() and mask.any():
            smooth = gaussian_filter(mask.astype(float), 0.7)
            ax.contour(smooth, levels=[0.5], colors="white", linestyles=style, linewidths=1.5, zorder=4)


def _draw_agent(ax, world: World) -> None:
    size = float(np.clip(9000.0 / max(world.board.shape), 34.0, 170.0))
    casing = [patheffects.withStroke(linewidth=3.4, foreground="white", alpha=0.85)]
    if len(world.trail) > 1:
        trail = np.array(world.trail)
        ax.plot(trail[:, 1], trail[:, 0], color=AGENT_COLOR, linewidth=1.3, alpha=0.55, linestyle=(0, (1, 1.6)), zorder=5)
    if world.path:
        path = np.array([world.pos, *world.path])
        ax.plot(path[:, 1], path[:, 0], color=AGENT_COLOR, linewidth=1.7, zorder=5, path_effects=casing, solid_capstyle="round")
    r, c = world.pos
    ax.scatter([c], [r], s=size * 2.6, c="white", alpha=0.55, linewidths=0, zorder=6)
    ax.scatter([c], [r], s=size, c=AGENT_COLOR, edgecolors="white", linewidths=1.4, zorder=7)
    if world.goal is not None:
        ax.scatter([world.goal[1]], [world.goal[0]], marker="*", s=size * 2.4, c=GOAL_COLOR, edgecolors=INK, linewidths=0.6, zorder=6)


def _dress(ax, board: Board) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlim(-0.5, board.shape[1] - 0.5)
    ax.set_ylim(board.shape[0] - 0.5, -0.5)
    for spine in ax.spines.values():
        spine.set_color(FRAME)
        spine.set_linewidth(0.9)


def _zone_handles() -> list:
    return [
        Line2D([], [], color=INK_SOFT, linewidth=1.8, label="현재 안전구역"),
        Line2D([], [], color=INK_SOFT, linewidth=1.5, linestyle=(0, (4, 2)), label="다음 안전구역"),
        Patch(color=OUTSIDE_TINT, alpha=0.3, label="구역 밖"),
    ]


def _mine_handle(label: str) -> Line2D:
    return Line2D([], [], marker="X", markersize=8, color=POINT_COLOR, markeredgecolor="white", linestyle="", label=label)


def _threat_marks(ax, layer: ThreatLayer, board: Board) -> list:
    """적과 드론의 위치를 그리고 범례 항목을 돌려준다."""
    label = _label(layer)
    size = max(_mark_size(board) * 1.6, 26.0)
    if isinstance(layer, EnemyLayer):
        if layer.facing is not None:
            # 부채꼴 중 벽에 막히지 않고 실제로 보이는 칸만 칠한다. 가구·창문 너머는 옅게 칠한다
            seen = np.zeros(board.shape, dtype=np.float32)
            for i, (r, c) in enumerate(layer.pos.tolist()):
                exposed, behind = layer._split((r, c), layer._sector(i))
                flat = seen.reshape(-1)
                flat[behind] = np.maximum(flat[behind], 0.45)
                flat[exposed] = 1.0
            seen[~board.passable] = 0.0
            rgba = np.zeros((*board.shape, 4))
            rgba[..., :3] = to_rgb(ENEMY_COLOR)
            rgba[..., 3] = 0.32 * seen
            ax.imshow(rgba, interpolation="nearest", extent=_extent(board), zorder=4)
        if len(layer.pos):
            ax.scatter(layer.pos[:, 1], layer.pos[:, 0], marker="^", s=size, c=ENEMY_COLOR, edgecolors="white", linewidths=0.7, zorder=5)
        marks = [Line2D([], [], marker="^", markersize=8, color=ENEMY_COLOR, markeredgecolor="white", linestyle="", label=f"{label} ({layer.spec.range_m:.0f}m)")]
        if layer.facing is not None:
            marks.append(Patch(color=ENEMY_COLOR, alpha=0.32, label=f"{label} 시야 ({layer.fov:.0f}도)"))
        return marks
    if isinstance(layer, ReconDroneLayer):
        for r, c in layer.cells.tolist():
            ax.add_patch(Circle((c, r), layer.radius, fill=True, facecolor=DRONE_COLOR, alpha=0.10, edgecolor=DRONE_COLOR, linewidth=0.8, zorder=4))
        if len(layer.cells):
            ax.scatter(layer.cells[:, 1], layer.cells[:, 0], marker="P", s=size, c=DRONE_COLOR, edgecolors="white", linewidths=0.7, zorder=5)
        return [Line2D([], [], marker="P", markersize=8, color=DRONE_COLOR, markeredgecolor="white", linestyle="", label=f"{label}와 시야")]
    if isinstance(layer, CollapseLayer):
        if len(layer.spots):
            ax.scatter(layer.spots[:, 1], layer.spots[:, 0], marker="v", s=size, c=COLLAPSE_COLOR, edgecolors="white", linewidths=0.7, zorder=5)
        return [Line2D([], [], marker="v", markersize=8, color=COLLAPSE_COLOR, markeredgecolor="white", linestyle="", label=f"{label} 자리")]
    return []


def _floor_labels(ax, board: Board) -> None:
    """층을 옆으로 이어 붙인 판에 층 번호를 단다."""
    plan = board.floors
    if plan is None:
        return
    for level in range(plan.count):
        ax.text(level * plan.stride + plan.width / 2 - 0.5, -0.9, f"{level + 1}층", ha="center", va="bottom",
                fontsize=8.5, color=INK_SOFT, zorder=8, clip_on=False)


def _label(layer) -> str:
    return str(layer.spec.params.get("label", layer.spec.name))


def draw_view(ax, world: World, view: str, legend: bool = True) -> list:
    """보기 하나를 그리고 범례 항목을 돌려준다."""
    board = world.board
    ax.imshow(terrain_art(board), extent=_extent(board), interpolation="antialiased", zorder=1)
    handles: list = []
    if view == "oracle":
        fields = 0
        for layer in world.layers:
            if isinstance(layer, (AttackDroneLayer, ShellingLayer)):
                continue
            if isinstance(layer, ThreatLayer):
                handles += _threat_marks(ax, layer, board)
            elif isinstance(layer, FieldLayer):
                color = layer.spec.params.get("color") or FIELD_COLORS[fields % len(FIELD_COLORS)]
                fields += 1
                _overlay(ax, layer.truth, color, board)
                handles.append(Patch(color=color, alpha=0.75, label=f"{_label(layer)} ({layer.spec.visibility.value})"))
            elif isinstance(layer, BlockLayer):
                _mark_rubble(ax, layer.truth, board)
                handles.append(_rubble_handle(f"실제 {_label(layer)}"))
            elif isinstance(layer, PointLayer):
                _mark_mines(ax, layer.truth, board)
                handles.append(_mine_handle(f"실제 {_label(layer)}"))
                if layer.prior is not None:
                    _mark_prior(ax, layer.prior, board)
                    handles.append(Line2D([], [], marker="o", markersize=8, markerfacecolor="none", color="#C99A1E", markeredgewidth=1.5, linestyle="", label="사전 지도 표시"))
    elif view == "agent":
        pub = world.public_view()
        _overlay(ax, pub.field_estimate, FIELD_COLORS[0], board)
        _overlay(ax, pub.exposure, FIELD_COLORS[2], board)
        if pub.threat_reach is not None:
            _overlay(ax, pub.threat_reach, ENEMY_COLOR, board, 0.5)
        _overlay(ax, pub.point_prob * (~pub.point_confirmed), "#F08A24", board, 0.78)
        _mark_mines(ax, pub.point_confirmed, board)
        if pub.known_blocked is not None:
            _mark_rubble(ax, pub.known_blocked, board)
        fog = np.zeros((*board.shape, 4))
        fog[..., :3] = to_rgb(PAPER)
        fog[..., 3] = 0.68 * gaussian_filter((~world.explored).astype(float), 0.8)
        ax.imshow(fog, interpolation="bilinear", extent=_extent(board), zorder=3)
        if any(isinstance(layer, FieldLayer) for layer in world.layers):
            handles.append(Patch(color=FIELD_COLORS[0], alpha=0.7, label="농도 추정"))
        if any(isinstance(layer, (PointLayer, EnemyLayer)) for layer in world.layers):
            handles.append(Patch(color="#F08A24", alpha=0.75, label="위험 확률"))
            handles.append(_mine_handle("확인된 위험"))
        if any(isinstance(layer, ThreatLayer) for layer in world.layers):
            handles.append(Patch(color=ENEMY_COLOR, alpha=0.5, label="위협 도달 추정"))
        if world.blocks:
            handles.append(_rubble_handle("확인한 잔해"))
    if view != "terrain":
        _draw_zone(ax, world)
        _draw_agent(ax, world)
        if world.goal is None:
            handles += _zone_handles()
        else:
            handles.append(Line2D([], [], marker="*", markersize=11, color=GOAL_COLOR, markeredgecolor=INK, linestyle="", label="목표"))
    _dress(ax, board)
    _floor_labels(ax, board)
    if handles and legend:
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3, fontsize=8, frameon=False, labelcolor=INK_SOFT)
    return handles


TITLES = {"terrain": "지형", "oracle": "신 보기", "agent": "에이전트 보기"}


def save_view(world: World, view: str, path: Path) -> None:
    setup_font()
    fig, ax = plt.subplots(figsize=(6.6, 7.2), dpi=140)
    draw_view(ax, world, view)
    h, w = world.board.shape
    ax.set_title(TITLES[view], loc="left", fontsize=12, fontweight="bold", pad=22)
    ax.text(0.0, 1.012, f"시드 {world.seed}  ·  {h}×{w}칸  ·  1칸 {world.board.cell_m:g}m  ·  {world.t}틱", transform=ax.transAxes, fontsize=8.5, color=INK_SOFT)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def render_rgb(world: World, view: str = "oracle") -> np.ndarray:
    setup_font()
    fig, ax = plt.subplots(figsize=(5, 5), dpi=100)
    draw_view(ax, world, view, legend=False)
    fig.tight_layout()
    fig.canvas.draw()
    rgb = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return rgb


def save_obs_debug(obs: dict[str, np.ndarray], path: Path) -> None:
    """64×64 축소와 32×32 확대 채널을 한 장에 그린다."""
    setup_font()
    n = len(CHANNELS)
    cols = 8
    rows = 2
    fig, axes = plt.subplots(rows * 2, cols, figsize=(cols * 1.7, rows * 2 * 1.9), dpi=130)
    for key, offset, name in (("global", 0, "축소"), ("local", rows, "확대")):
        for ch in range(n):
            ax = axes[offset + ch // cols, ch % cols]
            ax.imshow(obs[key][ch], vmin=0.0, vmax=1.0, cmap="viridis", interpolation="nearest")
            ax.set_title(f"{name} {ch}: {CHANNELS[ch]}", fontsize=7, color=INK_SOFT)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
