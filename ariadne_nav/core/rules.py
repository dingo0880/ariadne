"""비율 규칙: 마지막 안전구역 반지름 > 가장 긴 위협 거리 > 위협 탐지 거리.

깨지면 고를 게 없는 운 게임이 된다. 두 번째 조건은 사거리가 있어서 시야로 발견할 수
있는 위협에만 적용한다. 지뢰처럼 사거리가 0인 위협은 첫 번째 조건만 본다.
"""

from __future__ import annotations

from typing import Any

from ariadne_nav.core.safezone import CircleShrinkSchedule, SafeZoneSchedule
from ariadne_nav.hazards.model import HazardSpec


def check_ratio_rule(
    cfg: dict[str, Any], zone: SafeZoneSchedule, cell_m: float, specs: list[HazardSpec]
) -> list[str]:
    """어긴 내용을 문장으로 돌려준다. 원이 없는 목표형 판은 Step 4에서 따로 검사한다."""
    if not isinstance(zone, CircleShrinkSchedule):
        return []
    problems: list[str] = []
    final_m = zone.final_radius_cells * cell_m
    longest = max((s.range_m for s in specs), default=0.0)
    if final_m <= longest:
        problems.append(f"마지막 안전구역 반지름 {final_m:.0f}m가 가장 긴 위협 거리 {longest:.0f}m보다 길지 않다")
    detect_m = cfg.get("sight", {}).get("threat_detect_m")
    if detect_m is not None:
        for spec in specs:
            if 0.0 < spec.range_m <= float(detect_m):
                problems.append(f"{spec.name} 위협 거리 {spec.range_m:.0f}m가 탐지 거리 {detect_m:.0f}m보다 길지 않다")
    return problems
