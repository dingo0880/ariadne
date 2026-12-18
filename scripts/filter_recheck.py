"""위험 필터 점검만 다시 돌린다 (점검 보고서 R06: Solver.advance의 방향 전환 규칙을 고친 뒤).

Step 4 보고서와 같은 판(평가 시드 앞 40개)과 같은 방법(Greedy)으로 돌리고, 보고서의 예전 숫자와 나란히 적는다.
판, 비교 기준 결과, 성공률은 바뀌지 않는다. 바뀔 수 있는 것은 "필터가 살 길을 막은" 횟수뿐이다.

실행 (PC): python scripts/filter_recheck.py
결과: outputs/filter_recheck.md
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ariadne_nav.config import load_config  # noqa: E402
from ariadne_nav.eval.filter_check import run_filter_check  # noqa: E402
from ariadne_nav.eval.seeds import eval_seeds  # noqa: E402

# Step 4 보고서의 숫자: (보고서, 판단 수, 막은 판단, 막은 판)
BEFORE = {
    "retreat": ("2026-11-05_step4_retreat.md", 1453, 3, 1),
    "cbrn": ("2026-11-06_step4_cbrn.md", 1630, 1, 1),
    "urban": ("2026-11-07_step4_urban.md", 1007, 0, 0),
    "radiation": ("2026-11-07_step4_radiation.md", 900, 0, 0),
    "cqb": ("2026-11-07_step4_cqb.md", 500, 2, 2),
    "fire": ("2026-11-07_step4_fire.md", 258, 0, 0),
}
FILTER_SEEDS = 40


def main() -> None:
    lines = [
        "# 위험 필터 점검 다시 재기 (R06 수정 뒤)",
        "",
        "| 시나리오 | 보고서 | 예전: 판단 / 막음 / 막은 판 | 지금: 판단 / 막음 / 막은 판 | 걸린 시간 |",
        "|---|---|---|---|---|",
    ]
    target = ROOT / "outputs" / "filter_recheck.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    for scenario, (report, decisions, blocked, maps) in BEFORE.items():
        seeds = eval_seeds(load_config(scenario))[:FILTER_SEEDS]
        started = time.perf_counter()
        tested = run_filter_check(scenario, seeds)
        now = (sum(c.decisions for c in tested), sum(c.blocked for c in tested), sum(c.blocked > 0 for c in tested))
        lines.append(
            f"| {scenario} | {report} | {decisions} / {blocked} / {maps} | {now[0]} / {now[1]} / {now[2]} | {time.perf_counter() - started:.0f}초 |"
        )
        print(lines[-1], flush=True)
        target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("DONE", target)


if __name__ == "__main__":
    main()
