"""믿음 지도. 에이전트가 아는 것은 전부 여기에 들어 있다."""

from __future__ import annotations

import numpy as np

from ariadne_nav.sensing.los import disc_cells


class PointBelief:
    """점형 위험의 확률 지도와 확인된 칸."""

    def __init__(
        self,
        shape: tuple[int, int],
        prior: np.ndarray | None = None,
        neighbor_boost: float = 0.0,
        neighbor_radius: int = 0,
    ):
        self.prob = np.zeros(shape, dtype=np.float32) if prior is None else prior.astype(np.float32).copy()
        self.confirmed = np.zeros(shape, dtype=bool)
        # 살아서 밟은 칸. 지뢰는 움직이지 않으므로 이 칸은 다시 위험해지지 않는다.
        self.known_safe = np.zeros(shape, dtype=bool)
        self.neighbor_boost = neighbor_boost
        self.neighbor_radius = neighbor_radius

    def update(
        self,
        rr: np.ndarray,
        cc: np.ndarray,
        found: np.ndarray,
        detect_prob: float,
    ) -> int:
        """살펴본 칸(rr, cc)을 갱신하고 새로 발견한 개수를 돌려준다."""
        hit_r, hit_c = rr[found], cc[found]
        fresh = ~self.confirmed[hit_r, hit_c]
        new_r, new_c = hit_r[fresh], hit_c[fresh]
        new = int(new_r.size)
        self.confirmed[hit_r, hit_c] = True
        self.prob[hit_r, hit_c] = 1.0

        # 못 찾았다면 있을 확률이 내려간다 (베이즈 갱신)
        miss_r, miss_c = rr[~found], cc[~found]
        p = self.prob[miss_r, miss_c]
        stay = p * (1.0 - detect_prob)
        denom = stay + (1.0 - p)
        self.prob[miss_r, miss_c] = np.divide(stay, denom, out=np.zeros_like(p), where=denom > 0)
        if new and self.neighbor_boost > 0.0:
            self._raise_around(new_r, new_c)
        self.prob[self.known_safe] = 0.0
        self.prob[self.confirmed] = 1.0
        return new

    def _raise_around(self, rows: np.ndarray, cols: np.ndarray) -> None:
        """하나를 찾으면 같은 띠에 더 있을 수 있어서 주변 확률을 올린다."""
        h, w = self.prob.shape
        reach = self.neighbor_radius
        for r, c in zip(rows.tolist(), cols.tolist()):
            area = self.prob[max(0, r - reach) : min(h, r + reach + 1), max(0, c - reach) : min(w, c + reach + 1)]
            area[:] = 1.0 - (1.0 - area) * (1.0 - self.neighbor_boost)

    def clear(self, cell: tuple[int, int]) -> None:
        """살아서 밟은 칸에는 즉사 위험이 없다."""
        if not self.confirmed[cell]:
            self.prob[cell] = 0.0
            self.known_safe[cell] = True


class FieldBelief:
    """퍼짐형 위험의 농도 추정. 측정한 칸만 갱신한다."""

    def __init__(self, shape: tuple[int, int]):
        self.estimate = np.zeros(shape, dtype=np.float32)
        self.measured = np.zeros(shape, dtype=bool)

    def update(self, rr: np.ndarray, cc: np.ndarray, values: np.ndarray) -> None:
        self.estimate[rr, cc] = values
        self.measured[rr, cc] = True


class TrackBelief:
    """적과 드론의 믿음. 본 것과 들은 것만 들어간다.

    prob는 그 칸에 위협이 있을 확률이고, reach는 아는 위협이 닿을 수 있는 정도다.
    움직이는 위협은 시간이 지나면 둘 다 옅어진다. 고정된 위협은 decay가 1이라 남는다.
    """

    # 이 거리 안에서 다시 본 위협은 새로 발견한 것으로 치지 않는다
    SAME_TRACK_CELLS = 4
    FORGET_BELOW = 0.05

    def __init__(
        self,
        shape: tuple[int, int],
        decay: float,
        reach_cells: int,
        reach_mask: np.ndarray | None = None,
    ):
        self.shape = shape
        self.decay = decay
        self.reach_cells = reach_cells
        self.reach_mask = reach_mask
        self.prob = np.zeros(shape, dtype=np.float32)
        self.confirmed = np.zeros(shape, dtype=bool)
        self.reach = np.zeros(shape, dtype=np.float32)
        self.tracks: dict[tuple[int, int], float] = {}

    def fade(self) -> None:
        if self.decay >= 1.0:
            return
        self.prob *= self.decay
        self.prob[self.prob < self.FORGET_BELOW] = 0.0
        self.confirmed[:] = False
        self.tracks = {cell: f * self.decay for cell, f in self.tracks.items() if f * self.decay >= self.FORGET_BELOW}
        self._rebuild_reach()

    def _rebuild_reach(self) -> None:
        self.reach[:] = 0.0
        if self.reach_cells == 0:
            return
        for cell, fresh in self.tracks.items():
            rr, cc = disc_cells(self.shape, cell, self.reach_cells)
            self.reach[rr, cc] = np.maximum(self.reach[rr, cc], fresh)
        if self.reach_mask is not None:
            self.reach[~self.reach_mask] = 0.0

    def sight(self, rr: np.ndarray, cc: np.ndarray) -> int:
        """지금 본 위협을 적고 새로 발견한 수를 돌려준다."""
        new = 0
        near = self.SAME_TRACK_CELLS**2
        for r, c in zip(rr.tolist(), cc.tolist()):
            if not any((r - a) ** 2 + (c - b) ** 2 <= near for a, b in self.tracks):
                new += 1
            self.tracks[(r, c)] = 1.0
            self.prob[r, c] = 1.0
            self.confirmed[r, c] = True
        if rr.size:
            self._rebuild_reach()
        return new

    def hint(self, rr: np.ndarray, cc: np.ndarray, value: float) -> None:
        """소리 힌트. 대략 어디쯤이라는 낮은 확률만 올린다."""
        self.prob[rr, cc] = np.maximum(self.prob[rr, cc], value)
