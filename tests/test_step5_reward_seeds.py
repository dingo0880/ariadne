"""시간 초과 보상 시드 비교(eval/step5_reward_seeds.py)의 이름 규칙과 판정 (11/25)."""

from ariadne_nav.eval.step5_reward_seeds import ARMS, LATE, SEEDS, judge, methods, old_key


def test_methods_and_old_records():
    items = methods()
    names = [m["method"] for m in items]
    assert len(names) == len(set(names)) == len(SEEDS) * len(ARMS) * (1 + len(LATE))
    # 끝 저장본(300판)을 먼저 돌린다
    assert all(m["all"] for m in items[: len(SEEDS) * len(ARMS)])
    for m in items:
        assert m["model"].parts[-2 if m["point"] == "끝" else -3].endswith(f"seed{m['seed']}")
        assert ("timeout" in str(m["model"])) == (m["arm"] == "D")
        assert m["all"] == (m["point"] == "끝")
    assert old_key("ppo@B_s1_끝_det") == ("seeds", "ppo@B_s1_det")
    assert old_key("ppo@B_s2_40만_det") == ("curve", "ppo@B_s2_40만_det")
    assert old_key("ppo@B_s2_35만_det") is None
    assert old_key("ppo@D_s0_끝_det") == ("split", "ppo@D_final_det")
    assert old_key("ppo@D_s1_끝_det") is None


def _rad(per_seed):
    """per_seed: {시드: ((B 성공, B 사망), (D 성공, D 사망))}"""
    out = {}
    for s, values in per_seed.items():
        for arm, (succ, death) in zip(ARMS, values):
            out[(arm, s)] = {"success": succ, "death": death, "timeout": 100 - succ - death}
    return out


def test_judge_follows_the_rule():
    seed0 = {0: ((46, 36), (50, 37))}
    good = judge(_rad({**seed0, 1: ((43, 30), (47, 30)), 2: ((25, 33), (30, 31))}))
    assert good["판정"].startswith("시드 0에서 본 방향")
    deaths = judge(_rad({**seed0, 1: ((43, 30), (47, 35)), 2: ((25, 33), (30, 31))}))
    assert deaths["판정"].startswith("새 시드 둘 다 성공은 늘었지만 사망도")
    no = judge(_rad({**seed0, 1: ((43, 30), (43, 28)), 2: ((25, 33), (30, 31))}))
    assert no["판정"].startswith("시드 0의 성공 증가는 새 시드에서 재현되지 않았다")
    assert judge(_rad(seed0)) == {}
