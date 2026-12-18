"""학습 시드 비교 평가(eval/step5_seeds.py)의 이름 규칙과 판정 (11/25)."""

from ariadne_nav.eval.step5_seeds import SEEDS, judge, methods, old_name


def test_methods_pair_b_and_e_per_seed():
    names = [m[0] for m in methods()]
    assert len(names) == len(set(names)) == 4 * len(SEEDS)
    # 결정적을 먼저 돌린다
    assert all(n.endswith("det") for n in names[: 2 * len(SEEDS)])
    for name, model, config, sampled in methods():
        arm, seed = name.split("@")[1].split("_")[:2]
        assert model.parent.name.endswith(f"seed{seed[1:]}")
        assert ("recent" in model.parent.name) == (arm == "E")
        assert sampled == name.endswith("sample")
        assert config == ("ppo_split_recent" if arm == "E" else "ppo_path_risk")
    assert old_name("ppo@E_s0_det") == "ppo@E_final_det"
    assert old_name("ppo@B_s1_sample") is None


def _table(per_seed):
    """per_seed: {시드: ((B 성공, B 시간 초과), (E 성공, E 시간 초과))}"""
    out = []
    for s, ((bs, bt), (es, et)) in per_seed.items():
        for arm, (succ, to) in (("B", (bs, bt)), ("E", (es, et))):
            out.append({"method": f"ppo@{arm}_s{s}_det", "scenario": "all", "success": succ, "timeout": to,
                        "death": 300 - succ - to})
    return out


def test_judge_follows_the_user_rule():
    seed0 = {0: ((140, 27), (133, 53))}
    close = judge(_table({**seed0, 1: ((150, 20), (150, 30)), 2: ((145, 25), (140, 26))}))
    assert close["판정"].startswith("E는 여기서 마무리할 근거")
    # 새 시드 하나는 시간 초과가 줄었지만 성공 이득은 세 시드 모두 없다
    no_gain = judge(_table({**seed0, 1: ((150, 20), (150, 30)), 2: ((145, 25), (140, 20))}))
    assert no_gain["판정"].startswith("성공 이득은 세 시드 모두 없다")
    # 성공 방향이 시드마다 뒤집힌다
    flip = judge(_table({**seed0, 1: ((150, 20), (151, 30)), 2: ((145, 25), (140, 30))}))
    assert flip["판정"].startswith("이번 규모에서 E의 효과는 불확실")
    assert judge(_table(seed0)) == {}
