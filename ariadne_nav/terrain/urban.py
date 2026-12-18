"""도시 판 생성기. 층이 하나인 평면 판이다.

판을 길로 갈라 구획을 만들고, 구획을 골목으로 갈라 필지를 만든다. 필지마다 건물이나
빈터를 놓는다. 크기는 전부 m로 적으므로 칸 크기가 달라도 같은 도시가 나온다.

건물은 벽, 안쪽 바닥, 문 1~2개로 이루어진다. 안쪽 바닥의 건물 높이는 0이다. 그래야 사람이
방 안을 볼 수 있고, 지붕은 위쪽 가림으로 따로 표현된다. 문을 낼 곳이 없는 건물과 길에서
닿지 않는 빈터는 막아 버려서, 지나갈 수 있는 칸은 전부 서로 이어져 있다.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from scipy import ndimage

from ariadne_nav.core.board import Board, Terrain
from ariadne_nav.terrain.costs import blocked_steps, cover_maps, move_cost_map
from ariadne_nav.terrain.generator import fractal_noise

Box = tuple[int, int, int, int]
# 건물 벽 밖에서 문으로 들어설 수 있는 지형
OUTDOOR = (int(Terrain.GRASS), int(Terrain.ROAD), int(Terrain.ALLEY))
# 벽 고리 안에 바닥이 한 칸은 남는 가장 작은 건물
MIN_ROOM_CELLS = 3


def _partition(
    box: Box,
    low: int,
    high: int,
    gap_for: Callable[[int], int],
    mark: Callable[[int, int, int, int, int], None],
    rng: np.random.Generator,
) -> list[Box]:
    """box를 low~high 칸 크기로 가른다. 긴 쪽을 가르고, 틈의 폭은 gap_for(깊이)다."""
    done: list[Box] = []
    stack = [(*box, 0)]
    while stack:
        top, left, bottom, right, depth = stack.pop()
        rows, cols = bottom - top, right - left
        longest = max(rows, cols)
        gap = gap_for(depth)
        # 첫 칼질은 꼭 한다. 작은 판에서도 길이 하나는 나야 한다.
        if longest < 2 * low + gap or (depth > 0 and longest <= high and rng.random() < 0.5):
            done.append((top, left, bottom, right))
            continue
        at = int(rng.integers(low, longest - low - gap + 1))
        if rows >= cols:
            mark(top + at, left, top + at + gap, right, depth)
            stack.append((top, left, top + at, right, depth + 1))
            stack.append((top + at + gap, left, bottom, right, depth + 1))
        else:
            mark(top, left + at, bottom, left + at + gap, depth)
            stack.append((top, left, bottom, left + at, depth + 1))
            stack.append((top, left + at + gap, bottom, right, depth + 1))
    return done


def _door_spots(terrain: np.ndarray, box: Box) -> list[tuple[int, int]]:
    """모서리가 아닌 벽 칸 중 바깥쪽이 지나갈 수 있는 땅인 칸."""
    top, left, bottom, right = box
    h, w = terrain.shape
    spots: list[tuple[int, int]] = []
    for r in range(top + 1, bottom - 1):
        if left > 0 and int(terrain[r, left - 1]) in OUTDOOR:
            spots.append((r, left))
        if right < w and int(terrain[r, right]) in OUTDOOR:
            spots.append((r, right - 1))
    for c in range(left + 1, right - 1):
        if top > 0 and int(terrain[top - 1, c]) in OUTDOOR:
            spots.append((top, c))
        if bottom < h and int(terrain[bottom, c]) in OUTDOOR:
            spots.append((bottom - 1, c))
    return spots


def generate_urban(cfg: dict[str, Any], rng: np.random.Generator) -> Board:
    size = cfg["board"]["size"]
    shape = (size, size) if isinstance(size, int) else (int(size[0]), int(size[1]))
    cell_m = float(cfg["board"]["cell_m"])
    city = cfg["city"]
    tcfg = cfg["terrain"]
    h, w = shape

    def cells(metres: float) -> int:
        return max(1, int(round(float(metres) / cell_m)))

    noise = fractal_noise(shape, cell_m, tcfg["wavelength_m"], tcfg["octaves"], tcfg["persistence"], rng)
    relief = float(tcfg["relief_m"])
    height = np.clip(relief * (0.5 + 0.22 * noise), 0.0, relief).astype(np.float32)

    terrain = np.full(shape, int(Terrain.GRASS), dtype=np.int8)
    building = np.zeros(shape, dtype=np.float32)

    # 작은 디버깅 판에서도 길이 하나는 나도록 조각 크기의 하한을 판에 맞춘다
    side = min(h, w)
    block_low = min(cells(city["block_m"][0]), side // 3)
    block_high = min(cells(city["block_m"][1]), side)
    lot_low = min(cells(city["lot_m"][0]), max(block_low // 2, MIN_ROOM_CELLS))
    lot_high = cells(city["lot_m"][1])
    main_road = cells(city["main_road_m"])
    side_road = cells(city["side_road_m"])
    main_depth = int(city["main_road_depth"])
    alley = cells(city["alley_m"])
    alley_share = float(city["alley_share"])

    def road_gap(depth: int) -> int:
        return main_road if depth < main_depth else side_road

    def paint_road(top: int, left: int, bottom: int, right: int, _depth: int) -> None:
        terrain[top:bottom, left:right] = int(Terrain.ROAD)

    def alley_gap(_depth: int) -> int:
        return alley if rng.random() < alley_share else 0

    def paint_alley(top: int, left: int, bottom: int, right: int, _depth: int) -> None:
        terrain[top:bottom, left:right] = int(Terrain.ALLEY)

    blocks = _partition((0, 0, h, w), block_low, block_high, road_gap, paint_road, rng)

    low_m, high_m = city["height_m"]
    tall_low, tall_high = city["tall_height_m"]
    rooms: list[tuple[Box, float]] = []
    for block in blocks:
        if rng.random() < float(city["plaza_share"]):
            continue
        for lot in _partition(block, lot_low, lot_high, alley_gap, paint_alley, rng):
            if rng.random() >= float(city["building_share"]):
                continue
            tall = rng.random() < float(city["tall_share"])
            storey = float(rng.uniform(tall_low, tall_high) if tall else rng.uniform(low_m, high_m))
            top, left, bottom, right = lot
            terrain[top:bottom, left:right] = int(Terrain.WALL)
            building[top:bottom, left:right] = storey
            if bottom - top >= MIN_ROOM_CELLS and right - left >= MIN_ROOM_CELLS:
                terrain[top + 1 : bottom - 1, left + 1 : right - 1] = int(Terrain.FLOOR)
                building[top + 1 : bottom - 1, left + 1 : right - 1] = 0.0
                rooms.append((lot, storey))

    # 벽을 다 세운 뒤에 문을 낸다. 옆 건물에 막힌 벽에는 문을 낼 수 없다.
    for lot, storey in rooms:
        spots = _door_spots(terrain, lot)
        top, left, bottom, right = lot
        if not spots:
            terrain[top + 1 : bottom - 1, left + 1 : right - 1] = int(Terrain.WALL)
            building[top + 1 : bottom - 1, left + 1 : right - 1] = storey
            continue
        count = min(len(spots), int(rng.integers(1, 3)))
        for pick in rng.choice(len(spots), size=count, replace=False).tolist():
            terrain[spots[pick]] = int(Terrain.DOOR)

    # 길에서 닿지 않는 곳은 막는다. 대각선 걸음은 양옆이 열려 있어야 하므로 상하좌우로만 잇는다.
    labels, count = ndimage.label(terrain != int(Terrain.WALL))
    if count > 1:
        sizes = np.bincount(labels.ravel(), minlength=count + 1)
        sizes[0] = 0
        closed = (labels != int(sizes.argmax())) & (labels > 0)
        terrain[closed] = int(Terrain.WALL)
        building[closed] = float(low_m)

    side_cover, top_cover = cover_maps(terrain, cfg)
    return Board(
        cell_m=cell_m,
        height_m=height,
        building_height_m=building,
        terrain=terrain,
        move_cost=move_cost_map(terrain, height, cell_m, cfg),
        side_cover=side_cover,
        top_cover=top_cover,
        blocked_steps=blocked_steps(height, cell_m, float(cfg["slope"]["max_slope"])),
    )
