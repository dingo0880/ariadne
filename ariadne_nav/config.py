"""configs/ 의 YAML을 읽어 공통 규칙과 시나리오 설정을 합친다."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

# 설정은 패키지 안에 있다. 설치해서 써도 같은 위치에서 읽는다.
CONFIG_DIR = Path(__file__).resolve().parent / "configs"


def deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    """over의 값을 base 위에 덮어쓴 새 딕셔너리를 돌려준다."""
    out = deepcopy(base)
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = deepcopy(value)
    return out


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def list_scenarios(config_dir: Path | None = None) -> list[str]:
    root = config_dir or CONFIG_DIR
    return sorted(p.stem for p in (root / "scenarios").glob("*.yaml"))


def load_config(
    scenario: str,
    overrides: dict[str, Any] | None = None,
    config_dir: Path | None = None,
) -> dict[str, Any]:
    root = config_dir or CONFIG_DIR
    path = root / "scenarios" / f"{scenario}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"시나리오 설정이 없습니다: {path}")
    cfg = deep_merge(_read_yaml(root / "common.yaml"), _read_yaml(path))
    if overrides:
        cfg = deep_merge(cfg, overrides)
    cfg["scenario"] = scenario
    return cfg
