"""일반화 시험(eval/step5_generalize.py, 11/27)의 조합 정의와 판정 규칙."""

from ariadne_nav.eval.step5_generalize import TEST, TRAIN, classify, methods, seen_combos, unseen_names


def test_unseen_combos_are_the_three_fixed_before_testing():
    seen = seen_combos()
    assert {s: unseen_names(s, seen) for s in TEST} == {"cbrn": {"radiation"}, "urban": {"sniper"}, "fire": {"collapse"}}
    for s in TRAIN:
        assert unseen_names(s, seen) == set()


def test_classify_follows_the_rule():
    assert classify(0.05, 0.01, 0.09, -0.02) == "B가 Greedy보다 낫다"
    assert classify(0.05, 0.01, 0.09, 0.01) == "구분되지 않는다"  # 사망이 늘면 낫다고 하지 않는다
    assert classify(-0.05, -0.09, -0.01, -0.03) == "B가 Greedy보다 못하다"
    assert classify(0.01, -0.02, 0.04, -0.01) == "구분되지 않는다"


def test_methods_are_greedy_and_b_finals():
    names = [m["method"] for m in methods()]
    assert names == ["greedy", "ppo@B_s0_det", "ppo@B_s1_det", "ppo@B_s2_det"]
    assert all(m["model"].name == "final.zip" for m in methods() if m["model"] is not None)
