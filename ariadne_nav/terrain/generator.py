"""야외 지형 생성기.

고도와 숲은 m 기준 파장으로 만든 노이즈라서, 판을 키우면 같은 축척의 땅이 넓어진다.
물과 숲은 분위수로 칸 수를 정하기 때문에 판 크기와 상관없이 비율이 유지된다.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import map_coordinates

from ariadne_nav.core.board import Board, Terrain
from ariadne_nav.terrain.costs import blocked_steps, cover_maps, move_cost_map


def smallest_cells(values: np.ndarray, count: int) -> np.ndarray:
    """값이 작은 칸 count개를 고른다.

    값이 같으면 앞 칸이 먼저다. argpartition은 값이 같은 칸을 CPU 명령어에 따라 다르게 골라서,
    같은 시드라도 컴퓨터마다 판이 달라진다.
    """
    return np.argsort(values, kind="stable")[:count]


def fractal_noise(
    shape: tuple[int, int],
    cell_m: float,
    wavelength_m: float,
    octaves: int,
    persistence: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """분산이 대략 1인 프랙탈 노이즈. 파장은 m 단위라 칸 크기에 맞춰 환산한다."""
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    total = np.zeros(shape, dtype=np.float64)
    power = 0.0
    amp = 1.0
    wavelength = wavelength_m
    for _ in range(octaves):
        spacing = max(wavelength / cell_m, 1.0)
        lattice = rng.standard_normal((int(h / spacing) + 5, int(w / spacing) + 5))
        oy, ox = rng.uniform(1.0, 2.0, 2)
        total += amp * map_coordinates(
            lattice, [yy / spacing + oy, xx / spacing + ox], order=3, mode="nearest"
        )
        power += amp * amp
        amp *= persistence
        wavelength /= 2.0
    return (total / np.sqrt(power)).astype(np.float32)


def _carve_roads(
    shape: tuple[int, int], cell_m: float, spacing_m: float, rng: np.random.Generator
) -> np.ndarray:
    """판을 가로지르는 구불구불한 길을 만든다. 물 위를 지나면 다리가 된다."""
    h, w = shape
    roads = np.zeros(shape, dtype=bool)
    if spacing_m <= 0.0:
        return roads
    count = max(1, int(round(w * cell_m / spacing_m)))
    for i in range(count):
        horizontal = i % 2 == 0
        length, across = (w, h) if horizontal else (h, w)
        drift = np.clip(np.cumsum(rng.integers(-1, 2, length)), -across // 3, across // 3)
        start = int(rng.integers(across // 4, max(across // 4 + 1, 3 * across // 4)))
        line = np.clip(start + drift, 0, across - 1)
        along = np.arange(length)
        # 끊기지 않게 한 줄 더 이어 그린다
        prev = np.concatenate(([line[0]], line[:-1]))
        if horizontal:
            roads[line, along] = True
            roads[prev, along] = True
        else:
            roads[along, line] = True
            roads[along, prev] = True
    return roads


def generate_outdoor(cfg: dict[str, Any], rng: np.random.Generator) -> Board:
    size = cfg["board"]["size"]
    shape = (size, size) if isinstance(size, int) else (int(size[0]), int(size[1]))
    cell_m = float(cfg["board"]["cell_m"])
    tcfg = cfg["terrain"]

    noise = fractal_noise(
        shape, cell_m, tcfg["wavelength_m"], tcfg["octaves"], tcfg["persistence"], rng
    )
    relief = float(tcfg["relief_m"])
    height = np.clip(relief * (0.5 + 0.22 * noise), 0.0, relief).astype(np.float32)

    # 높이가 같은 칸이 많아도 정한 비율만큼만 물이 되도록 칸 수로 고른다
    want_water = int(round(float(tcfg["water_frac"]) * height.size))
    water = np.zeros(shape, dtype=bool)
    if want_water > 0:
        lowest = smallest_cells(height.ravel(), want_water)
        water.ravel()[lowest] = True
        height = np.maximum(height, height.ravel()[lowest].max())

    roads = _carve_roads(shape, cell_m, float(tcfg["road_spacing_m"]), rng)

    moisture = fractal_noise(
        shape, cell_m, tcfg["forest_wavelength_m"], max(2, tcfg["octaves"]), tcfg["persistence"], rng
    )
    land = ~water & ~roads
    want = int(round(float(tcfg["forest_frac"]) * shape[0] * shape[1]))
    candidates = np.flatnonzero(land)
    want = min(want, candidates.size)
    forest = np.zeros(shape, dtype=bool)
    if want > 0:
        chosen = candidates[smallest_cells(-moisture.ravel()[candidates], want)]
        forest.ravel()[chosen] = True

    terrain = np.full(shape, int(Terrain.GRASS), dtype=np.int8)
    terrain[forest] = int(Terrain.FOREST)
    terrain[water] = int(Terrain.WATER)
    terrain[roads] = int(Terrain.ROAD)

    side, top = cover_maps(terrain, cfg)
    return Board(
        cell_m=cell_m,
        height_m=height,
        building_height_m=np.zeros(shape, dtype=np.float32),
        terrain=terrain,
        move_cost=move_cost_map(terrain, height, cell_m, cfg),
        side_cover=side,
        top_cover=top,
        blocked_steps=blocked_steps(height, cell_m, float(cfg["slope"]["max_slope"])),
    )
