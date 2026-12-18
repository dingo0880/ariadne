"""H1 효과 범위 (11/29, 기존 기록 재분석). 계획은 PROGRESS.md 11/29 "H1 효과 범위 계획".

ChainSurvival d1(목표까지 보기)과 d0(후보까지만)의 판별 성공을 두 번의 사전 기록 평가(930000번대, 940000번대)에서
모아 성공률 차이 d1 − d0의 95% 구간을 낸다. 판 단위 재표집 10000번(난수 0), 보조로 정규 근사.

실행: python scripts/h1_bound.py  → docs/results/2026-11-29_h1_bound.md
"""

import csv
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "docs" / "results"
SCEN = ("retreat", "radiation", "cqb", "cbrn", "urban", "fire")
NAMES = {"retreat": "후퇴/전진", "radiation": "방사능", "cqb": "CQB", "cbrn": "화생방", "urban": "시가전", "fire": "건물 화재"}


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load() -> list[tuple[str, str, int, dict[str, dict[str, str]]]]:
    """(평가, 시나리오, 시드, {방법: 줄})."""
    out = []
    for sc in SCEN:
        rows = _rows(RES / "2026-11-20_chain" / f"2026-11-20_chain_{sc}_results.csv")
        by: dict[int, dict[str, dict[str, str]]] = {}
        for r in rows:
            if r["method"] in ("chain_d0", "chain_d1"):
                by.setdefault(int(r["seed"]), {})[r["method"]] = r
        out += [("930000", sc, s, m) for s, m in sorted(by.items())]
        by = {}
        for m in ("chain_d0", "chain_d1"):
            for part in ("940000", "940100"):
                for r in _rows(RES / "2026-11-23_chain2" / f"2026-11-24_{sc}__{m}__{part}.csv"):
                    by.setdefault(int(r["seed"]), {})[m] = r
        out += [("940000", sc, s, m) for s, m in sorted(by.items())]
    return out


def bound(d: np.ndarray, rng: np.random.Generator, n_boot: int = 10000) -> tuple[float, float, float, float, float]:
    """평균 차이, 재표집 구간, 정규 근사 구간."""
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    se = d.std(ddof=1) / np.sqrt(len(d))
    return float(d.mean()), float(lo), float(hi), float(d.mean() - 1.96 * se), float(d.mean() + 1.96 * se)


def main() -> None:
    data = load()
    for ev in ("930000", "940000"):
        n = sum(1 for e, *_ in data if e == ev)
        assert n == 1200, (ev, n)
    ok = lambda r: float(r["outcome"] == "SUCCESS")  # noqa: E731
    lines = ["# H1 효과 범위 (11/29, 기존 기록 재분석)", "",
             "ChainSurvival d1(목표까지 이어서 보기) − d0(후보까지만), 성공률 차이. 판 단위 재표집 10000번(난수 0), 95% 구간.",
             "두 평가는 각각 판정 기준을 먼저 적은 사전 기록 평가다. 이 표는 둘을 합친 재분석이고 새 판정이 아니다.", "",
             "| 묶음 | 판 | d1만 : d0만 | McNemar p | 차이 | 재표집 95% 구간 | 정규 근사 구간 |", "|---|---|---|---|---|---|---|"]
    groups = [("두 평가 합 (주)", lambda e, s: True), ("930000번대 (11/20)", lambda e, s: e == "930000"),
              ("940000번대 (11/24)", lambda e, s: e == "940000")]
    groups += [(NAMES[sc] + " (합)", lambda e, s, sc=sc: s == sc) for sc in SCEN]
    main_row = None
    for title, pick in groups:
        sel = [m for e, s, _, m in data if pick(e, s)]
        a = np.array([ok(m["chain_d1"]) for m in sel])
        b = np.array([ok(m["chain_d0"]) for m in sel])
        only_a, only_b = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
        p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
        mean, lo, hi, nlo, nhi = bound(a - b, np.random.default_rng(0))
        lines.append(f"| {title} | {len(sel)} | {only_a} : {only_b} | {p:.3f} | {mean:+.1%} | [{lo:+.1%}, {hi:+.1%}] | [{nlo:+.1%}, {nhi:+.1%}] |")
        if main_row is None:
            main_row = (mean, lo, hi, only_a, only_b, len(sel), only_a + only_b)
    mean, lo, hi, oa, ob, n, disc = main_row
    lines += ["", f"**읽기: H1(목표까지 이어서 보기)의 성공 효과는 있더라도 {hi:+.1%}p 이하다 (2400판, 95% 구간 [{lo:+.1%}, {hi:+.1%}]).**",
              f"- 두 규칙이 다르게 끝난 판은 {disc}/{n}판({disc / n:.1%})뿐이다. 나머지 판에서는 두 규칙이 같은 결과를 냈다.",
              "- 원인(11/29 v2 개발 시드 점검): 보이는 위험도 시야(200m) 안에서만 알고, 우회로가 있으면 목표까지 보는 점수가 모든 후보에서 같아진다."]
    text = "\n".join(lines)
    print(text)
    (RES / "2026-11-29_h1_bound.md").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
