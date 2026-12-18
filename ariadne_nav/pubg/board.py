"""배그 재현 판 (11/29, CLAUDE.md 7장). 에란겔 지형 한 장과 경기 기록을 읽는다. 학습에는 쓰지 않는다.

- 지형: `scripts/pubg_build_map.py`가 만든 npz (물·길·숲, 고도 m). 시드가 바꾸지 않는다.
- 경기: `scripts/pubg_extract.py`가 만든 경기별 json. 시드가 경기를 고른다.
기록은 outputs/pubg/ 아래에 있고 git에 넣지 않는다.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from ariadne_nav.core.board import Board
from ariadne_nav.terrain.costs import blocked_steps, cover_maps, move_cost_map

ROOT = Path(__file__).resolve().parents[2]
MAP_CM = 816000.0


def _path(raw: str) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else ROOT / p


@lru_cache(maxsize=4)
def _load_map(path: str) -> tuple[np.ndarray, np.ndarray, float]:
    data = np.load(_path(path))
    meta = json.loads(str(data["meta"]))
    return data["height_m"].astype(np.float32), data["terrain"].astype(np.int8), float(meta["cell_m"])


def generate_pubg(cfg: dict[str, Any], rng: np.random.Generator) -> Board:
    """지형은 고정이라 rng를 쓰지 않는다."""
    del rng
    height, terrain, cell_m = _load_map(str(cfg["pubg"]["map_file"]))
    size = int(cfg["board"]["size"])
    if terrain.shape != (size, size) or abs(cell_m - float(cfg["board"]["cell_m"])) > 1e-6:
        raise ValueError(f"지형 파일({terrain.shape}, {cell_m}m)이 설정({size}, {cfg['board']['cell_m']}m)과 다릅니다")
    side, top = cover_maps(terrain, cfg)
    return Board(
        cell_m=cell_m,
        height_m=height.copy(),
        building_height_m=np.zeros(terrain.shape, dtype=np.float32),
        terrain=terrain.copy(),
        move_cost=move_cost_map(terrain, height, cell_m, cfg),
        side_cover=side,
        top_cover=top,
        blocked_steps=blocked_steps(height, cell_m, float(cfg["slope"]["max_slope"])),
    )


@dataclass
class MatchRecord:
    match_id: str
    duration_s: float
    landings: list[list]  # (초, x, y, 종류)
    kills: list[list]  # (초, 킬한 x, y, 죽은 x, y, 거리 m, 킬한 종류, 죽은 종류)
    zones: list[list]  # (초, 현재 x, y, r, 다음 x, y, r)


@lru_cache(maxsize=8)
def match_ids(split: str, manifest: str) -> tuple[str, ...]:
    import csv

    rows = list(csv.DictReader(open(_path(manifest), encoding="utf-8")))
    return tuple(sorted(r["match_id"] for r in rows if r["split"] == split))


@lru_cache(maxsize=16)
def load_match(match_dir: str, match_id: str) -> MatchRecord:
    raw = json.loads((_path(match_dir) / f"{match_id}.json").read_text(encoding="utf-8"))
    return MatchRecord(match_id, float(raw["duration_s"]), raw["landings"], raw["kills"], raw["zones"])


def match_for_seed(cfg: dict[str, Any], seed: int) -> MatchRecord:
    """시드 → 경기. 경기 번호는 시드를 경기 수로 나눈 나머지다 (경기 id 순서)."""
    p = cfg["pubg"]
    ids = match_ids(str(p["split"]), str(p["manifest"]))
    if not ids:
        raise ValueError(f"{p['split']} 경기가 없습니다")
    return load_match(str(p["match_dir"]), ids[seed % len(ids)])


def to_cell(x_cm: float, y_cm: float, size: int) -> tuple[int, int]:
    """기록 좌표(cm, 왼쪽 위가 원점, 아래로 y)를 칸으로."""
    c = MAP_CM / size
    return int(np.clip(y_cm // c, 0, size - 1)), int(np.clip(x_cm // c, 0, size - 1))
