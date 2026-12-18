"""안전구역 일정. 자기장은 위험이 아니라 이 일정으로 처리한다."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np


class SafeZoneSchedule(ABC):
    """에이전트는 current_mask와 next_mask만 받는다. future_masks는 신 전용이다."""

    end_tick: int | None = None
    num_stages: int = 0
    # 마지막 구역의 중심. 맵 생성에만 쓴다.
    final_center: tuple[float, float] | None = None

    @abstractmethod
    def current_mask(self, t: int) -> np.ndarray: ...

    @abstractmethod
    def next_mask(self, t: int) -> np.ndarray: ...

    @abstractmethod
    def future_masks(self, t: int) -> list[np.ndarray]: ...

    @abstractmethod
    def outside_damage(self, t: int) -> float: ...

    @abstractmethod
    def stage(self, t: int) -> int: ...

    def ticks_to_next(self, t: int) -> int | None:
        """다음 구역이 현재 구역이 될 때까지 남은 틱. 정해진 일정이 없으면 None."""
        return None


class NoShrinkSchedule(SafeZoneSchedule):
    """목표형 기본값. 재난형·전투형 일정은 해당 시나리오 Step에서 만든다."""

    def __init__(self, shape: tuple[int, int]):
        self._mask = np.ones(shape, dtype=bool)

    def current_mask(self, t: int) -> np.ndarray:
        return self._mask

    def next_mask(self, t: int) -> np.ndarray:
        return self._mask

    def future_masks(self, t: int) -> list[np.ndarray]:
        return []

    def outside_damage(self, t: int) -> float:
        return 0.0

    def stage(self, t: int) -> int:
        return 0


@dataclass(frozen=True)
class Circle:
    cy: float
    cx: float
    r: float


class CircleShrinkSchedule(SafeZoneSchedule):
    """원이 '대기 → 축소'를 반복한다. 다음 원은 현재 원 안에서 만든다."""

    def __init__(self, shape: tuple[int, int], zcfg: dict[str, Any], rng: np.random.Generator):
        self.shape = shape
        h, w = shape
        self.wait = int(zcfg["wait_ticks"])
        self.shrink = int(zcfg["shrink_ticks"])
        self.num_stages = int(zcfg["stages"])
        self.damage = [float(d) for d in zcfg["outside_damage"]]
        if len(self.damage) < self.num_stages:
            raise ValueError("outside_damage 개수가 단계 수보다 적습니다")
        ratio = float(zcfg["radius_ratio"])

        circles = [Circle(h / 2, w / 2, float(zcfg["initial_radius_frac"]) * min(h, w))]
        for _ in range(self.num_stages):
            cur = circles[-1]
            new_r = cur.r * ratio
            angle = rng.uniform(0.0, 2.0 * np.pi)
            dist = (cur.r - new_r) * np.sqrt(rng.uniform())
            circles.append(
                Circle(cur.cy + dist * np.sin(angle), cur.cx + dist * np.cos(angle), new_r)
            )
        self.circles = circles
        self.final_center = (circles[-1].cy, circles[-1].cx)
        self.end_tick = (self.wait + self.shrink) * self.num_stages
        self._yy, self._xx = np.mgrid[0:h, 0:w].astype(np.float32)
        self._cached: tuple[Circle, np.ndarray] | None = None

    def stage(self, t: int) -> int:
        """지금까지 끝난 축소 횟수."""
        return min(self.num_stages, t // (self.wait + self.shrink))

    def ticks_to_next(self, t: int) -> int:
        cycle = self.wait + self.shrink
        return max(0, min((self.stage(t) + 1) * cycle, self.end_tick) - t)

    def _circle_at(self, t: int) -> Circle:
        i = self.stage(t)
        if i >= self.num_stages:
            return self.circles[-1]
        phase = t - i * (self.wait + self.shrink)
        a, b = self.circles[i], self.circles[i + 1]
        if phase < self.wait:
            return a
        f = (phase - self.wait) / self.shrink
        return Circle(a.cy + f * (b.cy - a.cy), a.cx + f * (b.cx - a.cx), a.r + f * (b.r - a.r))

    def circle_now(self, t: int) -> Circle:
        return self._circle_at(t)

    def circle_next(self, t: int) -> Circle:
        return self.circles[min(self.stage(t) + 1, self.num_stages)]

    def _mask(self, c: Circle) -> np.ndarray:
        d2 = (self._yy - c.cy) ** 2 + (self._xx - c.cx) ** 2
        return d2 <= c.r * c.r

    def current_mask(self, t: int) -> np.ndarray:
        c = self._circle_at(t)
        if self._cached is None or self._cached[0] != c:
            self._cached = (c, self._mask(c))
        return self._cached[1]

    def next_mask(self, t: int) -> np.ndarray:
        return self._mask(self.circles[min(self.stage(t) + 1, self.num_stages)])

    def future_masks(self, t: int) -> list[np.ndarray]:
        return [self._mask(c) for c in self.circles[self.stage(t) + 2 :]]

    def outside_damage(self, t: int) -> float:
        return self.damage[min(self.stage(t), self.num_stages - 1)]

    @property
    def final_radius_cells(self) -> float:
        return self.circles[-1].r


def build_zone(cfg: dict[str, Any], shape: tuple[int, int], rng: np.random.Generator) -> SafeZoneSchedule:
    zcfg = cfg.get("zone") or {"type": "none"}
    kind = zcfg.get("type", "none")
    if kind == "circle":
        return CircleShrinkSchedule(shape, zcfg, rng)
    if kind == "none":
        return NoShrinkSchedule(shape)
    raise ValueError(f"알 수 없는 안전구역 종류: {kind}")
