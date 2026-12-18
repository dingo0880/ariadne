"""건물 층 생성기. 층 여러 개를 옆으로 이어 붙인 평면 판이다.

층마다 바깥벽, 복도, 방, 문, 계단이 있다. 복도와 계단 자리는 모든 층이 같고 방 나누기는
층마다 다르다. 실제 건물도 층마다 뼈대(복도·계단실)는 같고 방 배치만 다르기 때문이다.
층 사이에는 벽 한 줄을 두어 시야와 퍼짐이 옆 층으로 새지 않게 한다. 위아래 층은 계단
칸끼리만 이어진다 (`Board.links`). 이렇게 하면 걸음 그래프, 신, 시야, 위험 퍼짐을 거의 그대로
쓸 수 있다.

방마다 문이 1~2개다. 복도에 닿은 방은 복도 쪽에 문을 내고, 닿지 않은 방은 이미 이어진 옆
방으로 문을 낸다. 그래서 층 안의 모든 칸이 복도에서 닿는다. 1층 바깥벽에는 출입문 1~2개를
낸다. 문을 낼 곳이 없는 방은 벽으로 메운다.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage

from ariadne_nav.core.board import Board, FloorPlan, Terrain
from ariadne_nav.terrain.costs import blocked_steps, cover_maps, move_cost_map
from ariadne_nav.terrain.urban import _partition

CROSS = ndimage.generate_binary_structure(2, 1)
SIDES = ((1, 0), (-1, 0), (0, 1), (0, -1))


def _skeleton(rows: int, width: int, cfg: dict[str, Any], cells, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, list]:
    """모든 층이 같이 쓰는 뼈대. (지형, 복도, 방 구획)을 돌려준다."""
    terrain = np.full((rows, width), int(Terrain.FLOOR), dtype=np.int8)
    terrain[[0, -1], :] = int(Terrain.WALL)
    terrain[:, [0, -1]] = int(Terrain.WALL)
    corridor = np.zeros((rows, width), dtype=bool)
    hall = cells(cfg["corridor_m"])
    cuts = int(cfg["corridor_cuts"])

    def gap_for(depth: int) -> int:
        # 복도 양옆에 벽 한 줄씩. 깊은 칼질은 복도 없이 끝낸다
        return hall + 2 if depth < cuts else 0

    def paint(top: int, left: int, bottom: int, right: int, _depth: int) -> None:
        terrain[top:bottom, left:right] = int(Terrain.WALL)
        if bottom - top > right - left:
            corridor[top:bottom, left + 1 : right - 1] = True
        else:
            corridor[top + 1 : bottom - 1, left:right] = True

    low, high = (cells(m) for m in cfg["block_m"])
    blocks = _partition((1, 1, rows - 1, width - 1), low, high, gap_for, paint, rng)
    # 칼질이 복도를 판 끝까지 그어서 복도 양옆 벽이 다음 복도를 막는다. 벽 하나 사이로 복도가
    # 마주 보면 그 벽을 튼다.
    terrain[corridor] = int(Terrain.FLOOR)
    for _ in range(2):
        open_wall = np.zeros_like(corridor)
        open_wall[1:-1, :] |= corridor[:-2, :] & corridor[2:, :]
        open_wall[:, 1:-1] |= corridor[:, :-2] & corridor[:, 2:]
        open_wall &= terrain == int(Terrain.WALL)
        open_wall[[0, -1], :] = False
        open_wall[:, [0, -1]] = False
        corridor |= open_wall
        terrain[open_wall] = int(Terrain.FLOOR)
    return terrain, corridor, blocks


def _rooms(terrain: np.ndarray, corridor: np.ndarray, blocks: list, cfg: dict[str, Any], cells, rng: np.random.Generator) -> np.ndarray:
    """구획을 방으로 나누고 문을 낸다. terrain을 고치고 방 번호를 돌려준다."""
    low, high = (cells(m) for m in cfg["room_m"])

    def wall(top: int, left: int, bottom: int, right: int, _depth: int) -> None:
        terrain[top:bottom, left:right] = int(Terrain.WALL)

    for block in blocks:
        _partition(block, low, high, lambda _d: 1, wall, rng)

    room = (terrain == int(Terrain.FLOOR)) & ~corridor
    labels, count = ndimage.label(room, CROSS)
    rows, width = terrain.shape
    # 문 후보: 벽 칸의 마주 보는 두 이웃이 (이 방, 복도) 또는 (이 방, 다른 방)인 곳
    to_hall: dict[int, list] = {i: [] for i in range(1, count + 1)}
    to_room: dict[int, list] = {i: [] for i in range(1, count + 1)}
    for r, c in np.argwhere(terrain == int(Terrain.WALL)).tolist():
        if r in (0, rows - 1) or c in (0, width - 1):
            continue
        for (ay, ax), (by, bx) in (((r - 1, c), (r + 1, c)), ((r, c - 1), (r, c + 1))):
            a, b = int(labels[ay, ax]), int(labels[by, bx])
            if a and corridor[by, bx]:
                to_hall[a].append((r, c))
            elif b and corridor[ay, ax]:
                to_hall[b].append((r, c))
            elif a and b and a != b:
                to_room[a].append(((r, c), b))
                to_room[b].append(((r, c), a))

    second = float(cfg["second_door_share"])
    linked = np.zeros(count + 1, dtype=bool)
    for i in range(1, count + 1):
        spots = to_hall[i]
        if spots:
            picks = rng.choice(len(spots), size=min(len(spots), 2 if rng.random() < second else 1), replace=False)
            for k in picks.tolist():
                terrain[spots[k]] = int(Terrain.DOOR)
            linked[i] = True
    # 복도에 닿지 않은 방은 이어진 옆 방으로 문을 낸다
    changed = True
    while changed:
        changed = False
        for i in range(1, count + 1):
            if linked[i]:
                continue
            options = [spot for spot, other in to_room[i] if linked[other]]
            if options:
                terrain[options[int(rng.integers(len(options)))]] = int(Terrain.DOOR)
                linked[i] = True
                changed = True
    # 집처럼 방끼리 바로 오가는 문을 더 낸다. 길이 여러 갈래가 된다.
    extra = float(cfg.get("room_door_share", 0.0))
    if extra > 0.0:
        pairs: dict[tuple[int, int], list] = {}
        for i in range(1, count + 1):
            for spot, other in to_room[i]:
                if i < other:
                    pairs.setdefault((i, other), []).append(spot)
        for (a, b), spots in sorted(pairs.items()):
            if linked[a] and linked[b] and rng.random() < extra:
                terrain[spots[int(rng.integers(len(spots)))]] = int(Terrain.DOOR)
    for i in np.flatnonzero(~linked[1:]).tolist():
        terrain[labels == i + 1] = int(Terrain.WALL)
    labels[terrain != int(Terrain.FLOOR)] = 0
    return labels


def _windows(terrain: np.ndarray, share: float, rng: np.random.Generator) -> None:
    """바깥벽에 창문을 낸다. 안쪽이 바닥인 벽 칸만 고른다. 지나갈 수 없고 너머가 보인다."""
    rows, width = terrain.shape
    for r in range(rows):
        for c in range(width):
            edge = r in (0, rows - 1) or c in (0, width - 1)
            corner = r in (0, rows - 1) and c in (0, width - 1)
            if not edge or corner or terrain[r, c] != int(Terrain.WALL):
                continue
            ir = 1 if r == 0 else rows - 2 if r == rows - 1 else r
            ic = 1 if c == 0 else width - 2 if c == width - 1 else c
            if terrain[ir, ic] == int(Terrain.FLOOR) and rng.random() < share:
                terrain[r, c] = int(Terrain.WINDOW)


SHAPES = ((1, 2), (2, 1), (2, 2), (1, 3), (3, 1))


def _furnish(terrain: np.ndarray, labels: np.ndarray, cfg: dict[str, Any], rng: np.random.Generator) -> None:
    """방에 가구를 놓는다. 벽 쪽을 먼저 쓰고, 문과 계단 앞은 비운다. 방 안이 끊기면 놓지 않는다."""
    density = float(cfg["furniture_per_m2"])
    tall_share = float(cfg["tall_furniture_share"])
    keep_clear = ndimage.binary_dilation(
        np.isin(terrain, (int(Terrain.DOOR), int(Terrain.STAIRS))), np.ones((3, 3), dtype=bool)
    )
    wall = np.isin(terrain, (int(Terrain.WALL), int(Terrain.WINDOW)))
    by_wall = ndimage.binary_dilation(wall, CROSS)
    for i in range(1, int(labels.max()) + 1):
        room = labels == i
        area = int(room.sum())
        tries = int(round(area * density))
        for _ in range(tries):
            h, w = SHAPES[int(rng.integers(len(SHAPES)))]
            kind = Terrain.TALL_FURNITURE if rng.random() < tall_share else Terrain.LOW_FURNITURE
            free = room & (terrain == int(Terrain.FLOOR)) & ~keep_clear
            anchors = np.argwhere(free & by_wall)
            if not len(anchors):
                break
            r, c = anchors[int(rng.integers(len(anchors)))]
            piece = (slice(r, r + h), slice(c, c + w))
            if r + h > terrain.shape[0] or c + w > terrain.shape[1] or not free[piece].all():
                continue
            terrain[piece] = int(kind)
            left = room & (terrain == int(Terrain.FLOOR))
            if ndimage.label(left, CROSS)[1] != 1 or not _doors_open(terrain, room):
                terrain[piece] = int(Terrain.FLOOR)


def _doors_open(terrain: np.ndarray, room: np.ndarray) -> bool:
    """방에 닿은 문마다 방 쪽 바닥이 한 칸 이상 남아 있는가."""
    floor = room & (terrain == int(Terrain.FLOOR))
    near_floor = ndimage.binary_dilation(floor, CROSS)
    touching = ndimage.binary_dilation(room, CROSS) & (terrain == int(Terrain.DOOR))
    return bool((near_floor[touching]).all())


def _stairs(corridor: np.ndarray, count: int, cells, size_m: float, rng: np.random.Generator) -> list[tuple[int, int]]:
    """계단 칸. 복도 위에 서로 멀리 떨어진 자리를 고른다."""
    side = cells(size_m)
    rows, width = corridor.shape
    spots = []
    for r in range(rows - side + 1):
        for c in range(width - side + 1):
            if corridor[r : r + side, c : c + side].all():
                spots.append((r, c))
    if not spots:
        return []
    anchors = np.array(spots)
    chosen = [int(rng.integers(len(anchors)))]
    while len(chosen) < count:
        gap = np.min([np.hypot(*(anchors - anchors[k]).T) for k in chosen], axis=0)
        if gap.max() < side * 2:
            break
        chosen.append(int(gap.argmax()))
    cells_out: list[tuple[int, int]] = []
    for k in chosen:
        r, c = anchors[k]
        cells_out += [(int(r + dr), int(c + dc)) for dr in range(side) for dc in range(side)]
    return cells_out


def _exits(terrain: np.ndarray, corridor: np.ndarray, count: int, rng: np.random.Generator) -> list[tuple[int, int]]:
    """1층 바깥벽의 출입문. 안쪽이 복도인 곳을 먼저, 없으면 방인 곳을 쓴다. 서로 멀리 둔다."""
    rows, width = terrain.shape
    inside_floor = (terrain == int(Terrain.FLOOR))
    hall, room = [], []
    for r in range(rows):
        for c in range(width):
            edge = r in (0, rows - 1) or c in (0, width - 1)
            corner = r in (0, rows - 1) and c in (0, width - 1)
            if not edge or corner:
                continue
            ir = 1 if r == 0 else rows - 2 if r == rows - 1 else r
            ic = 1 if c == 0 else width - 2 if c == width - 1 else c
            if inside_floor[ir, ic]:
                (hall if corridor[ir, ic] else room).append((r, c))
    pool = hall or room
    if not pool:
        return []
    picked = [pool[int(rng.integers(len(pool)))]]
    if count > 1 and len(pool) > 1:
        far = np.array([np.hypot(r - picked[0][0], c - picked[0][1]) for r, c in pool])
        if far.max() > min(rows, width) / 2:
            picked.append(pool[int(far.argmax())])
    return picked


def generate_building(cfg: dict[str, Any], rng: np.random.Generator) -> Board:
    bcfg = cfg["building"]
    cell_m = float(cfg["board"]["cell_m"])

    def cells(metres: float) -> int:
        return max(1, int(round(float(metres) / cell_m)))

    rows = width = cells(bcfg["floor_m"])
    low, high = bcfg["floors"]
    count = int(rng.integers(int(low), int(high) + 1))
    stride = width + 1
    shape = (rows, count * stride - 1)
    # 집 모양은 건물 둘레에 마당을 둔다. 1층 마당은 걸을 수 있고 위층 바깥은 허공이다.
    house = bcfg.get("style", "office") == "house"
    margin = cells(bcfg["yard_m"]) if house else 0
    inner = (slice(margin, rows - margin), slice(margin, width - margin))
    inner_rows, inner_width = rows - 2 * margin, width - 2 * margin

    base, corridor_inner, blocks = _skeleton(inner_rows, inner_width, bcfg, cells, rng)
    stair_inner = _stairs(corridor_inner, int(bcfg["stairs"]), cells, float(bcfg["stair_m"]), rng)
    stair_cells = [(r + margin, c + margin) for r, c in stair_inner]
    corridor_one = np.zeros((rows, width), dtype=bool)
    corridor_one[inner] = corridor_inner

    terrain = np.full(shape, int(Terrain.WALL), dtype=np.int8)
    corridor = np.zeros(shape, dtype=bool)
    floor_of = np.full(shape, -1, dtype=np.int64)
    rooms = np.zeros(shape, dtype=np.int64)
    yard = np.zeros(shape, dtype=bool)
    exits: list[tuple[int, int]] = []
    for level in range(count):
        layout = base.copy()
        labels = _rooms(layout, corridor_inner, blocks, bcfg, cells, rng)
        for r, c in stair_inner:
            layout[r, c] = int(Terrain.STAIRS)
        if level == 0:
            lo, hi = bcfg["exits"]
            for r, c in _exits(layout, corridor_inner, int(rng.integers(int(lo), int(hi) + 1)), rng):
                layout[r, c] = int(Terrain.DOOR)
                exits.append((r + margin, c + margin))
        if house:
            _windows(layout, float(bcfg["window_share"]), rng)
            _furnish(layout, labels, bcfg, rng)
            labels[layout != int(Terrain.FLOOR)] = 0
            tile = np.full((rows, width), int(Terrain.GRASS if level == 0 else Terrain.VOID), dtype=np.int8)
            tile[inner] = layout
            room_tile = np.zeros((rows, width), dtype=np.int64)
            room_tile[inner] = labels
        else:
            tile, room_tile = layout, labels
        cols = slice(level * stride, level * stride + width)
        terrain[:, cols] = tile
        corridor[:, cols] = corridor_one
        floor_of[:, cols] = level
        rooms[:, cols] = room_tile
        if house and level == 0:
            yard[:, cols] = tile == int(Terrain.GRASS)

    links = []
    for level in range(count - 1):
        for r, c in stair_cells:
            links.append((r * shape[1] + c + level * stride, r * shape[1] + c + (level + 1) * stride))
    links_arr = np.array(links, dtype=np.int64).reshape(-1, 2)

    height = np.zeros(shape, dtype=np.float32)
    storey = float(bcfg["floor_height_m"])
    building = np.where(terrain == int(Terrain.WALL), storey, 0.0).astype(np.float32)
    side_cover, top_cover = cover_maps(terrain, cfg)
    plan = FloorPlan(
        count=count, rows=rows, width=width, stride=stride, floor_of=floor_of, corridor=corridor,
        exits=exits, links=links_arr, floor_height_m=storey, rooms=rooms, yard=yard if house else None,
    )
    return Board(
        cell_m=cell_m,
        height_m=height,
        building_height_m=building,
        terrain=terrain,
        move_cost=move_cost_map(terrain, height, cell_m, cfg),
        side_cover=side_cover,
        top_cover=top_cover,
        floors=plan,
        blocked_steps=blocked_steps(height, cell_m, float(cfg["slope"]["max_slope"])),
    )
