"""고정한 규칙 기반 기준 3개 (11/24, docs/results/2026-11-24_freeze/FREEZE.md)가 그대로인지 본다.

클라우드 사본에서 가져왔다 (11/29). 전체 확인은 `python docs/results/2026-11-24_freeze/check_freeze.py`다.
"""

import csv
from pathlib import Path

import pytest

from ariadne_nav.config import load_config
from ariadne_nav.eval.runner import evaluate, make_agent

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "docs" / "results" / "2026-11-23_chain2"


def test_runner_knows_the_new_names():
    cfg = load_config("cqb")
    assert type(make_agent("chain_d0", cfg, 0)).__name__ == "ChainSurvival"
    assert make_agent("chain_d1", cfg, 0).lookahead and not make_agent("chain_d0", cfg, 0).lookahead
    assert type(make_agent("escape_v4", cfg, 0)).__name__ == "EscapeCountV4"


@pytest.mark.parametrize("method", ["greedy", "chain_d1", "escape_v4"])
def test_replay_matches_frozen_results(method):
    with (EVAL / f"2026-11-24_cqb__{method}__940000.csv").open(encoding="utf-8") as f:
        saved = {int(r["seed"]): r for r in csv.DictReader(f)}
    for e in evaluate("cqb", [method], range(940000, 940003), workers=1, judge=False):
        r = saved[e.seed]
        assert (e.outcome.name, str(e.ticks), f"{e.hp:.1f}", str(e.decisions)) == (r["outcome"], r["ticks"], r["hp"], r["decisions"])
