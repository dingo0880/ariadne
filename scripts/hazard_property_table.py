"""시나리오 설정의 위험을 공통 속성 여섯 개로 표에 뽑는다.

학습·시험 판의 속성 겹침을 보고할 때 쓴다. 분할 파일을 주면 시험 판의 위험마다 같은
성질 조합이 학습 판에 있었는지 표시한다.

실행: python scripts/hazard_property_table.py --split main_mixed
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from ariadne_nav.config import CONFIG_DIR, list_scenarios, load_config
from ariadne_nav.hazards.model import HazardSpec

HEAD = "| 시나리오 | 위험 | 영향 범위 | 고도 | 이동 | 시간 변화 | 관측 | 예상 피해 | 학습에서 본 조합 |"


def combo(spec: HazardSpec) -> tuple[str, ...]:
    """이 위험의 성질 조합. 사거리·확률 같은 숫자는 뺀다."""
    return (spec.visibility.name, spec.shape.name, spec.dynamics.name, spec.damage.name, spec.onset.name)


def specs_of(scenario: str) -> list[tuple[str, HazardSpec]]:
    cfg = load_config(scenario)
    return [(str(raw.get("label", raw["name"])), HazardSpec.from_config(raw)) for raw in cfg.get("hazards") or []]


def row(scenario: str, label: str, spec: HazardSpec, seen: str) -> str:
    p = spec.properties()
    reach = p["영향 범위"]["range_m"] or spec.params.get("patch_radius_m", 0.0)
    move = p["이동 여부"]
    observe = p["관측 가능성"]
    hurt = p["예상 피해"]
    amount = hurt["damage_per_tick"] or hurt["death_prob"]
    return (
        f"| {scenario} | {label} | {reach:.0f}m | {p['고도 차이']['viewer']} "
        f"| {move['kind']} {move['speed_mps']:.1f}m/s | {p['시간에 따른 변화']['onset']} "
        f"| {observe['kind']} {observe['detect_radius_m']:.0f}m | {hurt['kind']} {hurt['severity']}단계 {amount:g} | {seen} |"
    )


def table(scenarios: list[str], train: list[str] | None) -> list[str]:
    known = {name for name in list_scenarios()}
    seen: set[tuple[str, ...]] = set()
    for scenario in train or []:
        if scenario in known:
            seen |= {combo(spec) for _, spec in specs_of(scenario)}
    lines = [HEAD, "|" + "---|" * 9]
    for scenario in scenarios:
        if scenario not in known:
            lines.append(f"| {scenario} | (설정 없음) | | | | | | | |")
            continue
        for label, spec in specs_of(scenario):
            if train is None:
                mark = "-"
            elif scenario in train:
                mark = "학습 판"
            else:
                mark = "본 조합" if combo(spec) in seen else "처음 보는 조합"
            lines.append(row(scenario, label, spec, mark))
    return lines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default=None, help="configs/splits의 파일 이름")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    train = None
    scenarios = [s for s in list_scenarios() if not s.startswith(("debug_", "step1_"))]
    if args.split:
        with (CONFIG_DIR / "splits" / f"{args.split}.yaml").open(encoding="utf-8") as f:
            split = yaml.safe_load(f)
        train = list(split["train"])
        scenarios = train + list(split["test"])
    lines = table(scenarios, train)
    text = "\n".join(lines) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
