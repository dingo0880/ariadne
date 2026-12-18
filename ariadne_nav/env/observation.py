"""관측 만들기. PublicView만 입력으로 받기 때문에 숨은 정보가 들어올 길이 없다."""

from __future__ import annotations

from math import ceil
from typing import Any

import numpy as np

from ariadne_nav.core.board import Board
from ariadne_nav.core.world import PublicView

CHANNELS = (
    "점형 위험 확률",
    "점형 위험 확인됨",
    "퍼짐형 농도 추정",
    "피해 세기",
    "현재 안전구역",
    "다음 안전구역",
    "이동 비용",
    "가시선 높이",
    "옆 엄폐",
    "지금 시야",
    "방문한 칸",
    "목표 지점",
    "차량 위치",
    "노출 위험",
    "위쪽 엄폐",
    "위협 도달 확률",
)
NUM_CHANNELS = len(CHANNELS)
VECTOR_SIZE = 8
COST_CHANNEL = 6
AGGREGATE_CHANNELS = (13, 15)
# 평균으로 묶는 채널. 나머지는 최댓값으로 묶는다.
MEAN_CHANNELS = (6, 7, 8, 14)


class ReducedGrid:
    """판을 size×size 관측으로 묶는다. 작은 판은 늘리지 않고 패딩만 한다."""

    def __init__(self, shape: tuple[int, int], size: int):
        self.shape = shape
        self.size = size
        h, w = shape
        self.block = max(1, ceil(max(h, w) / size))
        self.ph = ceil(h / self.block) * self.block
        self.pw = ceil(w / self.block) * self.block

    def pool(self, a: np.ndarray, mean: bool, pad: float) -> np.ndarray:
        b = self.block
        h, w = self.shape
        if b == 1:
            pooled = a.astype(np.float32)
        else:
            if self.ph != h or self.pw != w:
                filled = np.full((self.ph, self.pw), pad, dtype=np.float32)
                filled[:h, :w] = a
            else:
                filled = a.astype(np.float32)
            blocks = filled.reshape(self.ph // b, b, self.pw // b, b)
            pooled = blocks.mean(axis=(1, 3)) if mean else blocks.max(axis=(1, 3))
        out = np.full((self.size, self.size), pad, dtype=np.float32)
        out[: pooled.shape[0], : pooled.shape[1]] = pooled
        return out

    def to_reduced(self, cell: tuple[int, int]) -> tuple[int, int]:
        return cell[0] // self.block, cell[1] // self.block


class ObservationBuilder:
    def __init__(self, board: Board, cfg: dict[str, Any]):
        obs = cfg["obs"]
        self.global_size = int(obs["global_size"])
        self.local_size = int(obs["local_size"])
        self.include_aggregate = bool(obs["include_aggregate_risk"])
        self.grid = ReducedGrid(board.shape, self.global_size)
        self.shape = board.shape

        cap = float(obs["move_cost_cap"])
        cost = np.where(np.isfinite(board.move_cost), board.move_cost / cap, 1.0)
        height_norm = float(cfg["terrain"]["height_norm_m"])
        self.static: dict[int, np.ndarray] = {
            COST_CHANNEL: np.clip(cost, 0.0, 1.0).astype(np.float32),
            7: np.clip(board.sight_height_m / height_norm, 0.0, 1.0).astype(np.float32),
            8: board.side_cover.astype(np.float32),
            14: board.top_cover.astype(np.float32),
        }
        self.height = board.height_m.astype(np.float32)
        self.height_norm = height_norm
        self.static_global = {
            ch: self.grid.pool(layer, ch in MEAN_CHANNELS, self._pad(ch)) for ch, layer in self.static.items()
        }
        self.blocked_seen = 0

    @staticmethod
    def _pad(channel: int) -> float:
        return 1.0 if channel == COST_CHANNEL else 0.0

    def _layers(self, v: PublicView) -> dict[int, np.ndarray]:
        layers: dict[int, np.ndarray] = {
            0: v.point_prob,
            1: v.point_confirmed,
            2: v.field_estimate,
            3: v.damage_intensity,
            4: v.safe_now,
            5: v.safe_next,
            9: v.view,
            10: v.visited,
        }
        if v.goal is not None:
            goal = np.zeros(self.shape, dtype=bool)
            goal[v.goal] = True
            layers[11] = goal
        if self.include_aggregate:
            layers[13] = v.exposure
            if v.threat_reach is not None:
                layers[15] = v.threat_reach
        return layers

    def _local(self, layer: np.ndarray, pos: tuple[int, int], pad: float) -> np.ndarray:
        size = self.local_size
        half = size // 2
        h, w = self.shape
        r0, c0 = pos[0] - half, pos[1] - half
        rs, cs = max(r0, 0), max(c0, 0)
        re, ce = min(r0 + size, h), min(c0 + size, w)
        out = np.full((size, size), pad, dtype=np.float32)
        out[rs - r0 : re - r0, cs - c0 : ce - c0] = layer[rs:re, cs:ce]
        return out

    def _show_blocked(self, blocked: np.ndarray) -> None:
        """확인한 잔해는 이동 비용 채널에서 지나갈 수 없는 칸이 된다."""
        count = int(blocked.sum())
        if count == self.blocked_seen:
            return
        self.blocked_seen = count
        self.static[COST_CHANNEL] = np.where(blocked, 1.0, self.static[COST_CHANNEL]).astype(np.float32)
        self.static_global[COST_CHANNEL] = self.grid.pool(self.static[COST_CHANNEL], True, self._pad(COST_CHANNEL))

    def build(self, v: PublicView) -> dict[str, np.ndarray]:
        if v.known_blocked is not None:
            self._show_blocked(v.known_blocked)
        layers = self._layers(v)
        size_g, size_l = self.global_size, self.local_size
        glob = np.zeros((NUM_CHANNELS, size_g, size_g), dtype=np.float32)
        local = np.zeros((NUM_CHANNELS, size_l, size_l), dtype=np.float32)
        for ch in range(NUM_CHANNELS):
            pad = self._pad(ch)
            if ch in self.static:
                glob[ch] = self.static_global[ch]
                local[ch] = self._local(self.static[ch], v.pos, pad)
            elif ch in layers:
                glob[ch] = self.grid.pool(layers[ch], False, pad)
                local[ch] = self._local(layers[ch], v.pos, pad)
        # 확대 창의 고도는 내 위치 기준 상대 고도다. 0.5가 나와 같은 높이다.
        relative = 0.5 + 0.5 * (self.height - self.height[v.pos]) / self.height_norm
        local[7] = self._local(np.clip(relative, 0.0, 1.0), v.pos, 0.0)

        stage = v.stage / v.num_stages if v.num_stages else 0.0
        vector = np.array(
            [
                v.hp / v.max_hp,
                v.time_left_frac,
                stage,
                float(v.gear),
                v.floor / max(v.num_floors - 1, 1),
                v.sight_scale,
                v.speed_scale,
                v.warning_frac,
            ],
            dtype=np.float32,
        )
        return {"global": glob, "local": local, "vector": vector}
