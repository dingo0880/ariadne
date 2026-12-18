"""PUBG 수집 스크립트의 가명 처리와 경기 단위 나눔 (네트워크 없이)."""

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("pubg_collect", Path(__file__).resolve().parents[1] / "scripts" / "pubg_collect.py")
pc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pc)


def test_pseudonymize_hides_names_and_keeps_identity_within_match():
    events = [
        {"_T": "LogPlayerPosition", "character": {"name": "Alice", "accountId": "account.abc", "location": {"x": 1.0}}},
        {"_T": "LogPlayerKillV2", "killer": {"name": "Alice"}, "victim": {"name": "Bob", "accountId": "account.def"}},
        {"_T": "LogPhaseChange", "playersInWhiteCircle": ["account.abc", "account.def"]},
    ]
    out = pc.pseudonymize(events, "m1")
    text = repr(out)
    assert "Alice" not in text and "Bob" not in text and "account." not in text
    assert out[0]["character"]["name"] == out[1]["killer"]["name"]
    assert out[0]["character"]["accountId"] == out[2]["playersInWhiteCircle"][0]
    assert out[0]["character"]["location"] == {"x": 1.0}
    assert pc.pseudonymize(events, "m2")[0]["character"]["name"] != out[0]["character"]["name"]  # 경기마다 다른 가명


def test_split_is_by_match_and_roughly_half():
    ids = [f"match-{i}" for i in range(2000)]
    splits = [pc.split_of(i) for i in ids]
    assert set(splits) == {"calibration", "evaluation"}
    assert 0.45 < splits.count("calibration") / len(ids) < 0.55
    assert all(pc.split_of(i) == s for i, s in zip(ids, splits))
