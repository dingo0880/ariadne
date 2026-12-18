"""위험 성질 5축과 공통 속성 여섯 개.

위험은 이름이 아니라 성질 조합으로 정의한다. 이름은 설정 파일 안에만 있고
관측에는 들어가지 않는다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Visibility(Enum):
    VISIBLE = "보임"
    NEAR = "가까이 가야 보임"
    HIDDEN = "안 보임"


class Shape(Enum):
    POINT = "점형"
    FIELD = "퍼짐형"
    GLOBAL = "전역"


class Dynamics(Enum):
    STATIC = "고정"
    SPREAD = "번짐"
    MOVE = "이동"
    SCHEDULED = "예정대로"
    REACTIVE = "반응"


class Damage(Enum):
    INSTANT_DEATH = "즉사"
    LETHAL_PROB = "확률적 치명"
    CUMULATIVE = "누적"
    BLOCK = "경로 차단"
    SLOW = "감속"
    VISION = "시야 감소"
    MODIFIER = "다른 위험을 부름"


class Onset(Enum):
    PRESENT = "처음부터"
    TIMED = "정해진 시각"
    RANDOM = "무작위"
    TRIGGERED = "조건에 따라"


class ViewerHeight(Enum):
    GROUND = "지상"
    HIGH = "높은 곳"
    AIR = "공중"


class DistanceProfile(Enum):
    """생성용 이름. 실제 사거리는 항상 range_m 숫자로 저장한다."""

    CLOSE = "근거리"
    MID = "중거리"
    LONG = "장거리"


@dataclass
class HazardSpec:
    name: str
    visibility: Visibility
    shape: Shape
    dynamics: Dynamics
    damage: Damage
    onset: Onset
    severity: int
    range_m: float = 0.0
    speed_mps: float = 0.0
    warning_ticks: int = 0
    damage_per_tick: float = 0.0
    death_prob: float = 0.0
    detect_radius_m: float = 0.0
    detect_prob: float = 1.0
    viewer_height: ViewerHeight = ViewerHeight.GROUND
    profile: DistanceProfile | None = None
    params: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_config(cls, raw: dict[str, Any]) -> "HazardSpec":
        known = {
            "name", "visibility", "shape", "dynamics", "damage", "onset", "severity",
            "range_m", "speed_mps", "warning_ticks", "damage_per_tick", "death_prob",
            "detect_radius_m", "detect_prob", "viewer_height", "profile",
        }
        return cls(
            name=raw["name"],
            visibility=Visibility[raw["visibility"]],
            shape=Shape[raw["shape"]],
            dynamics=Dynamics[raw["dynamics"]],
            damage=Damage[raw["damage"]],
            onset=Onset[raw.get("onset", "PRESENT")],
            severity=int(raw["severity"]),
            range_m=float(raw.get("range_m", 0.0)),
            speed_mps=float(raw.get("speed_mps", 0.0)),
            warning_ticks=int(raw.get("warning_ticks", 0)),
            damage_per_tick=float(raw.get("damage_per_tick", 0.0)),
            death_prob=float(raw.get("death_prob", 0.0)),
            detect_radius_m=float(raw.get("detect_radius_m", 0.0)),
            detect_prob=float(raw.get("detect_prob", 1.0)),
            viewer_height=ViewerHeight[raw.get("viewer_height", "GROUND")],
            profile=DistanceProfile[raw["profile"]] if raw.get("profile") else None,
            params={k: v for k, v in raw.items() if k not in known},
        )

    def properties(self) -> dict[str, dict[str, Any]]:
        """5축을 공통 속성 여섯 개로 읽는다. 종류는 범주로, 양은 숫자로 둔다."""
        return {
            "영향 범위": {"range_m": self.range_m},
            "고도 차이": {"viewer": self.viewer_height.value},
            "이동 여부": {"kind": self.dynamics.value, "speed_mps": self.speed_mps},
            "시간에 따른 변화": {"onset": self.onset.value, "warning_ticks": self.warning_ticks},
            "관측 가능성": {
                "kind": self.visibility.value,
                "detect_radius_m": self.detect_radius_m,
                "detect_prob": self.detect_prob,
            },
            "예상 피해": {
                "kind": self.damage.value,
                "severity": self.severity,
                "damage_per_tick": self.damage_per_tick,
                "death_prob": self.death_prob,
            },
        }
