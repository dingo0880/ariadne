"""난이도 탐색. 무작위와 신의 결과만 본다. 다른 방법의 성적은 보지 않는다.

실행: python -m ariadne_nav.eval.difficulty --scenario debug_chain
"""

from __future__ import annotations

import argparse
import csv
import itertools
from pathlib import Path

import numpy as np

from ariadne_nav.config import load_config
from ariadne_nav.core.world import Outcome, World
from ariadne_nav.eval.runner import evaluate, outcome_rates
from ariadne_nav.eval.seeds import TUNE_SEEDS, check_dev_seeds

OUTPUT = Path(__file__).resolve().parents[2] / "outputs" / "step3"
# 난이도를 맞추는 개발 시드. 표를 만드는 시드(1000~)와 겹치지 않는다.

GRIDS = {
    "debug_minefield": {
        "mines_per_km2": (350.0, 500.0),
        "map_error_rate": (0.4,),
        "wait_ticks": (10,),
        "shrink_ticks": (10, 8),
        "radius_ratio": (0.44, 0.33),
        "max_fill": (0.7,),
        "damage_scale": (1.0,),
    },
    "debug_chain": {
        "mines_per_km2": (250.0, 300.0),
        "map_error_rate": (0.4,),
        "wait_ticks": (6,),
        "shrink_ticks": (7, 6),
        "radius_ratio": (0.62,),
        "max_fill": (0.65,),
        "damage_scale": (0.5, 0.75, 1.0),
    },
    "debug_choke": {
        "mines_per_km2": (450.0, 650.0),
        "map_error_rate": (0.4, 0.6),
        "wait_ticks": (9,),
        "shrink_ticks": (9,),
        "radius_ratio": (0.62,),
        "max_fill": (0.8,),
        "damage_scale": (1.0,),
        "band_length_m": (160.0, 200.0),
    },
    "retreat": {
        "mine.count_per_km2": (22.0,),
        "ambush.death_prob": (0.03,),
        "shelling.death_prob": (0.01,),
        "attack_drone.death_prob": (0.01,),
        "max_ticks": (560,),
    },
    "cbrn": {
        "mine.count_per_km2": (11.0,),
        "chemical.damage_per_tick": (10.0,),
        "patrol.death_prob": (0.005,),
        "attack_drone.death_prob": (0.004,),
        "max_ticks": (620,),
    },
    "urban": {
        "ied.count_per_km2": (100.0, 140.0),
        "corner_enemy.death_prob": (0.04,),
        "patrol.death_prob": (0.03,),
        "max_ticks": (560,),
    },
    "cqb": {
        "room_enemy.death_prob": (0.08, 0.1, 0.12),
        "room_enemy.count": (10,),
        "patrol.death_prob": (0.05,),
        "max_ticks": (240,),
    },
    "fire": {
        "fire.sources": (3,),
        "hazard_warmup_ticks": (100,),
        "max_ticks": (300,),
    },
    "radiation": {
        "fallout.sources_per_km2": (0.8,),
        "hot_zone.sources_per_km2": (1.0,),
        "fallout.damage_per_tick": (6.0,),
        "max_ticks": (560,),
    },
}


def goal_overrides(scenario: str, combo: dict) -> dict:
    """목표형 판. 위험별 값을 이름으로 바꾼다."""
    cfg = load_config(scenario)
    hazards = []
    for raw in cfg["hazards"]:
        raw = dict(raw)
        for key, value in combo.items():
            name, _, field_name = key.partition(".")
            if name == raw["name"]:
                raw[field_name] = value
        hazards.append(raw)
    out = {"hazards": hazards, "max_ticks": combo.get("max_ticks", cfg["max_ticks"])}
    out.update({key: value for key, value in combo.items() if "." not in key and key != "max_ticks"})
    return out


def overrides_for(scenario: str, combo: dict) -> dict:
    cfg = load_config(scenario)
    if cfg["mode"] == "goal":
        return goal_overrides(scenario, combo)
    hazard = dict(cfg["hazards"][0])
    hazard["count_per_km2"] = combo["mines_per_km2"]
    hazard["prior_map"] = {**hazard["prior_map"], "map_error_rate": combo["map_error_rate"]}
    if "max_fill" in hazard["placement"]:
        hazard["placement"] = {**hazard["placement"], "max_fill": combo["max_fill"]}
    if "band_length_m" in combo:
        hazard["placement"] = {**hazard["placement"], "band_length_m": combo["band_length_m"]}
    wait, shrink = combo["wait_ticks"], combo["shrink_ticks"]
    damage = [d * combo["damage_scale"] for d in cfg["zone"]["outside_damage"]]
    return {
        "hazards": [hazard],
        "zone": {
            "wait_ticks": wait,
            "shrink_ticks": shrink,
            "radius_ratio": combo["radius_ratio"],
            "outside_damage": damage,
        },
        "max_ticks": (wait + shrink) * int(cfg["zone"]["stages"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", default="debug_chain", choices=sorted(GRIDS))
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    check_dev_seeds(TUNE_SEEDS, load_config(args.scenario))
    OUTPUT.mkdir(parents=True, exist_ok=True)

    out = OUTPUT / f"difficulty_{args.scenario}.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        names = list(GRIDS[args.scenario])
        writer.writerow([*names, "random_success", "oracle_solvable", "first_spawn_ok"])
        for values in itertools.product(*GRIDS[args.scenario].values()):
            over = overrides_for(args.scenario, dict(zip(names, values)))
            episodes = evaluate(args.scenario, ("random", "oracle"), TUNE_SEEDS, over, args.workers, judge=False)
            random_rate = outcome_rates([e for e in episodes if e.method == "random"])[Outcome.SUCCESS]
            oracle_rate = outcome_rates([e for e in episodes if e.method == "oracle"])[Outcome.SUCCESS]
            first = ""
            if "spawn" in load_config(args.scenario):
                # 출발지 규칙이 있는 판은 신이 항상 산다. 첫 후보로 살 수 있던 비율을 본다.
                cfg = load_config(args.scenario, over)
                first = float(np.mean([World(cfg, s).spawn_tries == 1 for s in TUNE_SEEDS[:60]]))
            row = [*values, random_rate, oracle_rate, first]
            writer.writerow(row)
            f.flush()
            print(" ".join(f"{v:.3g}" if v != "" else "-" for v in row), flush=True)
    print(f"표 저장: {out}")


if __name__ == "__main__":
    main()
