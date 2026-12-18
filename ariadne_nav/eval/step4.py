"""Step 4 결과. 목표형 판에서 비교 기준을 평가 시드 전부로 돌린다.

실행: python -m ariadne_nav.eval.step4
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ariadne_nav.eval.runner import GOAL_METHODS_V2
from ariadne_nav.eval.seeds import V2_SEEDS
from ariadne_nav.eval.step3 import run_scenario

SCENARIOS = {
    "retreat": "후퇴/전진 (목표형, 야외 10m)",
    "cbrn": "화생방 (목표형, 야외 20m)",
    "urban": "시가전 (목표형, 도시 3m)",
    "radiation": "방사능 (목표형, 도시 10m)",
    "cqb": "건물 통과 CQB (목표형, 건물 1m)",
    "fire": "건물 화재 (목표형, 건물 1m)",
}
OUTPUT = Path(__file__).resolve().parents[2] / "outputs" / "step4"
# EscapeCount v2 비교용 시드. 900000번대 결과를 본 뒤에 만든 규칙이라 새 시드로 잰다.


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=sorted(SCENARIOS), default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--no-gif", action="store_true")
    parser.add_argument("--reuse", action="store_true", help="저장된 평가 결과가 있으면 다시 돌리지 않는다")
    parser.add_argument("--v2", action="store_true", help="새 시드로 EscapeCount v2까지 비교한다")
    parser.add_argument("--with-v2", action="store_true", help="평가 시드에서 기존 방법과 EscapeCount v2를 함께 돌린다 (도시·건물 판)")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    chosen = [args.scenario] if args.scenario else list(SCENARIOS)
    text = ["# Step 4 결과 (EscapeCount v2, 새 시드)" if args.v2 else "# Step 4 결과", ""]
    summary = args.out / ("summary_v2.md" if args.v2 else "summary.md")
    for scenario in chosen:
        if args.v2:
            text += run_scenario(
                scenario, SCENARIOS[scenario], args.workers, args.out / f"{scenario}_v2", not args.no_gif,
                args.reuse, GOAL_METHODS_V2, V2_SEEDS, checks=False,
            )
        else:
            methods = GOAL_METHODS_V2 if args.with_v2 else None
            text += run_scenario(scenario, SCENARIOS[scenario], args.workers, args.out / scenario, not args.no_gif, args.reuse, methods)
        summary.write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))
    print(f"결과 저장: {args.out}")


if __name__ == "__main__":
    main()
