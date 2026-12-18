"""지형과 고도에서 이동 비용·엄폐 레이어를 만든다."""

from __future__ import annotations

from typing import Any

import numpy as np

from ariadne_nav.core.board import DIRS, SQRT2, TERRAIN_KEYS, Terrain

_SLOPED = (Terrain.GRASS, Terrain.ROAD, Terrain.FOREST, Terrain.ALLEY)


def slope_map(height_m: np.ndarray, cell_m: float) -> np.ndarray:
    """경사 = |∇height_m| / cell_m (단위 없음)."""
    if min(height_m.shape) < 2:
        return np.zeros_like(height_m)
    gy, gx = np.gradient(height_m, cell_m)
    return np.hypot(gy, gx)


def _lookup(table: dict[str, float]) -> np.ndarray:
    return np.array([float(table[TERRAIN_KEYS[t]]) for t in Terrain], dtype=np.float32)


def move_cost_map(
    terrain: np.ndarray, height_m: np.ndarray, cell_m: float, cfg: dict[str, Any]
) -> np.ndarray:
    base = _lookup(cfg["terrain_cost"])[terrain]
    outdoor = np.isin(terrain, [int(t) for t in _SLOPED])
    slope = slope_map(height_m, cell_m)
    cost = base.copy()
    cost[outdoor] += float(cfg["slope"]["uphill_k"]) * slope[outdoor]
    cost[outdoor & (slope > float(cfg["slope"]["max_slope"]))] = np.inf
    return cost


def blocked_steps(height_m: np.ndarray, cell_m: float, max_slope: float) -> np.ndarray:
    """칸 사이 고도차가 상한을 넘는 걸음. 중앙 차분은 좁은 절벽을 놓칠 수 있어서 따로 본다."""
    h, w = height_m.shape
    out = np.zeros((len(DIRS), h, w), dtype=bool)
    for i, (dr, dc) in enumerate(DIRS):
        src = (slice(max(0, -dr), h - max(0, dr)), slice(max(0, -dc), w - max(0, dc)))
        dst = (slice(max(0, dr), h - max(0, -dr)), slice(max(0, dc), w - max(0, -dc)))
        run = cell_m * (SQRT2 if dr and dc else 1.0)
        out[i][src] = np.abs(height_m[dst] - height_m[src]) / run > max_slope
    return out


def cover_maps(terrain: np.ndarray, cfg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    cover = cfg["cover"]
    side = _lookup({k: v["side"] for k, v in cover.items()})[terrain]
    top = _lookup({k: v["top"] for k, v in cover.items()})[terrain]
    return side, top
