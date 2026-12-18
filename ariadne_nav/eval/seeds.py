"""시드 관리. 쓰임이 다른 시드 범위를 모두 여기에 모은다.

- 개발·난이도 조정 0~199, 속도 재기 2000~2049
- 평가 (시나리오 설정의 eval, 기본 900000~900199)
- v2 평가 910000~910199 (EscapeCount v2를 처음 보는 판에서 잴 때 쓴 시드. 11/29 섞기 확인에도 씀)
- 섞기 확장 920000~920199 (11/29, 넘겨받는 쪽을 d1·v4로 바꾼 섞기)
- 배그 재현 판 평가 950000~950199 (11/29, 평가용 경기. 930000·940000번대는 클라우드 사본이 썼다)
- RL 학습·검증 (configs/rl/*.yaml, 1000000번대·2000000번대)

평가 시드는 고르지 않고 전부 쓴다. 개발·학습·검증 시드가 평가 시드와 겹치면 에러를 낸다.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

TUNE_SEEDS = range(0, 200)
TIMING_SEEDS = range(2000, 2050)
DEV_RANGES = (TUNE_SEEDS, TIMING_SEEDS)
V2_SEEDS = range(910000, 910200)
HYBRID_EXT_SEEDS = range(920000, 920200)
PUBG_EVAL_SEEDS = range(950000, 950200)


def eval_seeds(cfg: dict[str, Any]) -> range:
    first = int(cfg["eval"]["first_seed"])
    return range(first, first + int(cfg["eval"]["count"]))


def reserved_seeds(cfg: dict[str, Any]) -> tuple[range, ...]:
    """결과를 보고하는 데 쓴 시드. 개발·학습·검증에 쓰면 안 된다."""
    return (eval_seeds(cfg), V2_SEEDS, HYBRID_EXT_SEEDS, PUBG_EVAL_SEEDS)


def overlaps(a: range, b: range) -> bool:
    return a.start < b.stop and b.start < a.stop


def check_dev_seeds(seeds: Iterable[int], cfg: dict[str, Any]) -> None:
    """개발 시드가 평가 시드(v2 포함)와 겹치면 에러를 낸다."""
    chosen = set(seeds)
    for reserved in reserved_seeds(cfg):
        overlap = sorted(chosen & set(reserved))
        if overlap:
            raise ValueError(f"개발 시드가 평가 시드 {reserved.start}~{reserved.stop - 1}와 겹칩니다: {overlap[:5]}")
