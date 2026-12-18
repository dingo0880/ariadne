"""섞기 새 판 확인 (11/29): 판정 규칙과 짝짓기."""

from ariadne_nav.eval import step5_hybrid_confirm as hc


def test_classify_branches():
    assert hc.classify(0.01, 0.1, 0.0) == "Greedy보다 낫다 (확인됨)"
    assert hc.classify(0.01, 0.1, 0.01) == "구분되지 않는다 (확인되지 않음)"  # 사망이 늘면 확인이 아니다
    assert hc.classify(-0.1, -0.01, -0.2) == "Greedy보다 못하다"
    assert hc.classify(-0.01, 0.1, -0.1) == "구분되지 않는다 (확인되지 않음)"
    assert hc.classify(0.01, 0.1, 0.0, "순수 PPO") == "순수 PPO보다 낫다 (확인됨)"


def test_pure_ppo_runs_before_its_hybrids():
    names = [m for m, _, _ in hc.methods()]
    assert names[0] == "greedy"
    for s in hc.SEEDS:
        assert names.index(hc.ppo_name(s)) < names.index(hc.hyb_name(s, "or")) < names.index(hc.hyb_name(s, "time"))


def _rows(method, outcomes):
    return [{"method": method, "scenario": "retreat", "seed": str(i), "outcome": o, "loop_share": "0"} for i, o in enumerate(outcomes)]


def test_compare_pairs_boards_across_seeds():
    g = _rows("greedy", ["DEAD_LETHAL", "SUCCESS", "DEAD_INSTANT", "TIMEOUT"])
    rows = list(g)
    for s in hc.SEEDS:
        rows += _rows(hc.hyb_name(s, "or"), ["SUCCESS", "SUCCESS", "DEAD_INSTANT", "SUCCESS"])
    st = hc.compare(rows, ("retreat",), lambda s: hc.hyb_name(s, "or"), lambda s: "greedy")
    assert st["boards"] == 4
    assert st["합"]["old_성공"] == 3 and st["합"]["new_성공"] == 9
    assert st["합"]["얻은 성공"] == 6 and st["합"]["잃은 성공"] == 0
    assert abs(st["성공 차이"][0] - 0.5) < 1e-9 and abs(st["사망 차이"][0] + 0.25) < 1e-9
