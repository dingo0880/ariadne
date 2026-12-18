"""다른 PC에서 판과 결과가 같은지 본다.

docs/results의 Step 4 결과 파일에 있는 판 일부를 이 PC에서 다시 돌려 줄마다 비교한다.
끝 이유, 틱, 체력(저장값이 소수 한 자리라 0.05까지), 판단 수, 죽인 원인, 지뢰가 지도에 있었는지를 본다.
판단 시간은 PC마다 다르므로 보지 않는다.

실행: python scripts/result_recheck.py [--count 20] [--methods random greedy] [--workers N]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ariadne_nav.eval.report import read_results  # noqa: E402
from ariadne_nav.eval.runner import Episode, evaluate  # noqa: E402

RESULTS = ROOT / "docs" / "results"
FILES = {
    "retreat": "2026-11-05_step4_retreat_results.csv",
    "cbrn": "2026-11-06_step4_cbrn_results.csv",
    "urban": "2026-11-07_step4_urban_results.csv",
    "radiation": "2026-11-07_step4_radiation_results.csv",
    "cqb": "2026-11-07_step4_cqb_results.csv",
    "fire": "2026-11-07_step4_fire_results.csv",
}
FIRST_SEED = 900000


def differences(old: Episode, new: Episode) -> list[str]:
    diffs = []
    for name in ("outcome", "ticks", "decisions", "killer", "mine_on_map"):
        a, b = getattr(old, name), getattr(new, name)
        if a != b:
            diffs.append(f"{name} {a} -> {b}")
    if abs(old.hp - new.hp) > 0.05 + 1e-9:
        diffs.append(f"hp {old.hp:.1f} -> {new.hp:.1f}")
    return diffs


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--methods", nargs="+", default=["random", "greedy"])
    parser.add_argument("--scenarios", nargs="+", default=list(FILES), choices=list(FILES))
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    seeds = range(FIRST_SEED, FIRST_SEED + args.count)
    total = 0
    bad = 0
    for scenario in args.scenarios:
        saved = {(e.method, e.seed): e for e in read_results(RESULTS / FILES[scenario])}
        start = time.perf_counter()
        fresh = evaluate(scenario, args.methods, seeds, workers=args.workers, judge=False)
        spent = time.perf_counter() - start
        mismatch = 0
        for new in fresh:
            old = saved.get((new.method, new.seed))
            if old is None:
                print(f"  {scenario} {new.method} {new.seed}: 저장된 결과 없음")
                mismatch += 1
                continue
            diffs = differences(old, new)
            if diffs:
                mismatch += 1
                print(f"  {scenario} {new.method} {new.seed}: " + ", ".join(diffs))
        total += len(fresh)
        bad += mismatch
        print(f"{scenario}: {len(fresh)}판 중 다름 {mismatch} ({spent:.0f}초)", flush=True)
    print(f"합계: {total}판 중 다름 {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
