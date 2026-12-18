"""B 학습 곡선 평가(eval/step5_curve.py)의 이름 규칙과 판정 (11/25)."""

from ariadne_nav.eval.step5_curve import CURVE, SEEDS, judge, methods, old_name, shape


def test_methods_cover_each_seed_in_time_order():
    items = methods()
    assert len({m[0] for m in items}) == len(items) == len(SEEDS) * (len(CURVE) + 1)
    for s in SEEDS:
        points = [p for _, _, seed, p in items if seed == s]
        assert points == [*CURVE, "끝"]
    for name, model, s, point in items:
        assert model.parts[-2 if point == "끝" else -3] == f"split_B_separate_seed{s}"
    assert old_name("ppo@B_s2_끝_det") == "ppo@B_s2_det"
    assert old_name("ppo@B_s2_40만_det") is None


def _curve(succ, death):
    return [{"success": a, "death": b} for a, b in zip(succ, death)]


def test_shape():
    assert shape(_curve([40, 42, 42, 45], [40] * 4)) == "늘어남"
    assert shape(_curve([40, 48, 44, 45], [40] * 4)) == "좋아졌다가 떨어짐"
    assert shape(_curve([40, 38, 39, 40], [40] * 4)) == "그대로"


def _table(per_seed):
    """per_seed: {시드: [(성공, 사망) 시점마다]}"""
    return [{"seed": s, "point": p, "success": a, "death": b, "timeout": 100 - a - b}
            for s, values in per_seed.items() for p, (a, b) in zip(CURVE, values)]


def test_judge_follows_the_rule():
    rising = [(40, 40), (42, 40), (44, 38), (46, 39)]
    assert judge(_table({0: rising, 1: rising, 2: rising}))["판정"].startswith("B의 학습량을 한 단계 늘려")
    # 한 시드에서 사망이 늘면 근거가 약하다
    more_deaths = [(40, 30), (42, 32), (44, 33), (46, 35)]
    assert judge(_table({0: rising, 1: rising, 2: more_deaths}))["판정"].startswith("40만 시점의 숫자만으로")
    # 한 시드가 중간에 좋아졌다가 떨어진다
    peak = [(40, 40), (50, 35), (44, 38), (46, 39)]
    assert judge(_table({0: rising, 1: peak, 2: rising}))["판정"].startswith("40만 시점의 숫자만으로")
    assert judge(_table({0: rising, 1: rising})) == {}
