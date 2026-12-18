"""B와 E(최근 이동 기록)의 학습 기록 요약 (11/24, 학습 판 기록만, 검증 판 안 씀).

- 학습 중 성공·시간 초과·사망 비율 (10만 판단 구간, 30만 판단 뒤 시나리오별)
- 갱신 기록: 자르기 계수, 정책·가치 기울기 중앙값, 엔트로피
- E의 후보 요약 첫 층에서 새 입력 2열(0으로 시작)이 얼마나 움직였나

  python scripts/recent_train_stats.py     # 결과 outputs/step5_recent/train_stats.txt
  python scripts/recent_train_stats.py --seeds 0 1 2 --out outputs/step5_seeds/train_stats.txt   # 학습 시드 비교 (11/25)
"""

import argparse
import csv
import io
import statistics
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "outputs" / "rl"
OUT = ROOT / "outputs" / "step5_recent" / "train_stats.txt"
STEPS = 403200
OLD_COLS = 76  # 경로 위험까지의 후보 요약 입력 열 수 (E에서 새 열은 76, 77)


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _state(path: Path) -> dict:
    with zipfile.ZipFile(path) as z:
        return torch.load(io.BytesIO(z.read("policy.pth")), map_location="cpu")


def _run(lines: list[str], name: str) -> None:
    ep = [r for r in _rows(RUNS / name / "episodes.csv") if int(r["timesteps"]) <= STEPS]
    lines.append(f"== {name}: 학습 판 {len(ep)}개")
    for lo, hi in ((0, 100000), (100000, 200000), (200000, 300000), (300000, STEPS)):
        part = [r for r in ep if lo < int(r["timesteps"]) <= hi]
        c, n = Counter(r["outcome"] for r in part), len(part)
        lines.append(f"  {lo // 1000:>3}k~{hi // 1000:>3}k 판 {n:5d}  성공 {c['SUCCESS'] / n:.3f}  시간 초과 {c['TIMEOUT'] / n:.3f}  "
                     f"사망 {(n - c['SUCCESS'] - c['TIMEOUT']) / n:.3f}")
    by = defaultdict(list)
    for r in ep:
        if int(r["timesteps"]) > 300000:
            by[r["scenario"]].append(r["outcome"])
    for scen, outcomes in sorted(by.items()):
        c, n = Counter(outcomes), len(outcomes)
        lines.append(f"   30만 뒤 {scen:10s} 판 {n:4d}  성공 {c['SUCCESS'] / n:.3f}  시간 초과 {c['TIMEOUT'] / n:.3f}")
    probe = _rows(RUNS / name / "probe_steps.csv")
    clip = [float(r["clip_coef"]) for r in probe]
    lines.append(
        f"  갱신 기록: 자르기 계수 중앙값 {statistics.median(clip):.4f}, 잘린 갱신 {sum(x < 1 for x in clip) / len(clip):.0%}, "
        f"정책 기울기 중앙값 {statistics.median(float(r['g_pol']) for r in probe):.4g}, "
        f"가치 기울기 중앙값 {statistics.median(float(r['g_val']) for r in probe):.4g}, "
        f"엔트로피 처음 {float(probe[0]['entropy']):.3f} → 끝 {float(probe[-1]['entropy']):.3f}")


def _new_columns(lines: list[str], seed: int, titled: bool) -> None:
    start = _state(RUNS / f"split_E_recent_seed{seed}" / "initial.zip")
    end = _state(RUNS / f"split_E_recent_seed{seed}" / "final.zip")
    lines.append(f"== E 시드 {seed} 후보 요약 첫 층 (평균 |w|)" if titled else "== E 후보 요약 첫 층 (평균 |w|)")
    for side in ("pi", "vf"):
        key = f"{side}_features_extractor.candidate.0.weight"
        w0, w1 = start[key].numpy(), end[key].numpy()
        lines.append(
            f"  {side}: 학습 전 새 열 최대 |w| {np.abs(w0[:, OLD_COLS:]).max():.1f}, "
            f"끝 새 열(되밟음) {np.abs(w1[:, OLD_COLS]).mean():.4f}, (비슷한 선택) {np.abs(w1[:, OLD_COLS + 1]).mean():.4f}, "
            f"끝 기존 열 {np.abs(w1[:, :OLD_COLS]).mean():.4f}, 기존 열이 움직인 평균 {np.abs(w1 - w0)[:, :OLD_COLS].mean():.4f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    lines: list[str] = []
    for s in args.seeds:
        for name in (f"split_B_separate_seed{s}", f"split_E_recent_seed{s}"):
            _run(lines, name)
    # 시드 하나만 볼 때는 11/24 기록과 같은 제목을 쓴다
    for s in args.seeds:
        _new_columns(lines, s, titled=len(args.seeds) > 1)
    text = "\n".join(lines)
    out = args.out if args.out.is_absolute() else ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
