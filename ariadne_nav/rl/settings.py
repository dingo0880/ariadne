"""RL 설정과 시드 범위."""

from __future__ import annotations

from typing import Any

import yaml

from ariadne_nav.config import CONFIG_DIR, load_config
from ariadne_nav.eval.seeds import DEV_RANGES, overlaps, reserved_seeds


def load_rl_config(name: str = "ppo_main") -> dict[str, Any]:
    with (CONFIG_DIR / "rl" / f"{name}.yaml").open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with (CONFIG_DIR / "splits" / f"{cfg['split']}.yaml").open(encoding="utf-8") as f:
        split = yaml.safe_load(f)
    cfg["train_scenarios"] = list(split["train"])
    cfg["test_scenarios"] = list(split["test"])
    check_seed_ranges(cfg)
    return cfg


def seed_range(cfg: dict[str, Any], role: str) -> range:
    """role은 train, validation, compare (비교 전용 검증 판), holdout (다음 합격 판정용 미사용 판, 11/11)."""
    spec = cfg["seeds"][role]
    first, count = int(spec["first"]), int(spec["count"])
    if first < 0 or count <= 0:
        raise ValueError(f"{role}: first는 0 이상, count는 1 이상이어야 합니다")
    return range(first, first + count)


def check_seed_ranges(cfg: dict[str, Any]) -> None:
    """학습·검증 시드가 평가(v2 포함)·개발 시드와 겹치거나 서로 겹치면 에러를 낸다.

    평가 시드 범위는 시나리오 설정마다 읽는다 (eval/seeds.py가 모든 범위를 관리한다).
    """
    train, val = seed_range(cfg, "train"), seed_range(cfg, "validation")
    roles = [("학습", train), ("검증", val)]
    if "compare" in cfg["seeds"]:
        roles.append(("비교 전용 검증", seed_range(cfg, "compare")))
    if "holdout" in cfg["seeds"]:
        roles.append(("합격 판정용", seed_range(cfg, "holdout")))
    used: set[range] = set(DEV_RANGES)
    for scenario in cfg.get("train_scenarios", []) + cfg.get("test_scenarios", []):
        used.update(reserved_seeds(load_config(scenario)))
    for name, seeds in roles:
        for other in sorted(used, key=lambda r: r.start):
            if overlaps(seeds, other):
                raise ValueError(f"{name} 시드 {seeds.start}~{seeds.stop - 1}가 이미 쓰는 시드 {other.start}~{other.stop - 1}와 겹칩니다")
    for i, (name_a, a) in enumerate(roles):
        for name_b, b in roles[i + 1:]:
            if overlaps(a, b):
                raise ValueError(f"{name_a} 시드와 {name_b} 시드가 겹칩니다")


def scenario_config(cfg: dict[str, Any], scenario: str) -> dict[str, Any]:
    """RL이 쓰는 시나리오 설정. 판과 보상은 그대로이고 관측에 후보 특징만 더한다."""
    return load_config(scenario, cfg.get("overrides"))
