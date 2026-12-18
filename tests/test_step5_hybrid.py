"""학습 없이 섞기 (eval/step5_hybrid.py, 11/29): 넘기는 조건과 판정."""

from types import SimpleNamespace

import numpy as np
import pytest

from ariadne_nav.eval.step5_hybrid import LOOP_COUNT, TIME_MARGIN, Hybrid, judge


class Fixed:
    def __init__(self, action):
        self.action, self.calls = action, 0

    def act(self, obs, info):
        self.calls += 1
        return self.action


def _info(t, pos, to_goal, deadline):
    grid = np.full((10, 10), np.inf)
    grid[pos] = to_goal
    return {"t": t, "view": SimpleNamespace(pos=pos, deadline_ticks=deadline), "to_goal": grid}


def test_switches_on_the_loop_count_and_stays():
    agent = Hybrid(Fixed(0), Fixed(1), "or")
    # 두 칸을 오가며 목표까지 시간이 줄지 않으면 세 번째 판단부터 맴돌기 규칙에 걸린다
    acts = [agent.act({}, _info(8 * k, (5, 5) if k % 2 == 0 else (5, 8), 50.0, 500)) for k in range(LOOP_COUNT + 4)]
    first = acts.index(1)
    assert agent.loops >= LOOP_COUNT and agent.switched[2] == "loop"
    assert first == LOOP_COUNT + 1  # 판단 2번부터 걸리므로 8번째 걸림은 판단 9번
    assert all(a == 0 for a in acts[:first]) and all(a == 1 for a in acts[first:])


def test_time_rule_and_variants():
    tight = _info(0, (2, 2), 100.0, int(TIME_MARGIN * 100))
    roomy = _info(0, (2, 2), 100.0, int(TIME_MARGIN * 100) + 1)
    assert Hybrid(Fixed(0), Fixed(1), "or").act({}, tight) == 1
    assert Hybrid(Fixed(0), Fixed(1), "time").act({}, tight) == 1
    assert Hybrid(Fixed(0), Fixed(1), "loop").act({}, tight) == 0  # 맴돌기만 보는 변형은 시간을 보지 않는다
    assert Hybrid(Fixed(0), Fixed(1), "or").act({}, roomy) == 0
    # 목표까지 길이 없으면(inf) 시간 조건으로 넘기지 않는다
    assert Hybrid(Fixed(0), Fixed(1), "time").act({}, _info(0, (2, 2), np.inf, 1)) == 0
    with pytest.raises(ValueError):
        Hybrid(Fixed(0), Fixed(1), "never")


def test_judge_three_ways():
    st = lambda o_s, n_s, o_d, n_d: {"old_성공": o_s, "new_성공": n_s, "old_사망": o_d, "new_사망": n_d}  # noqa: E731
    g = (149, 149)
    assert judge({0: st(*g[:1], 160, 149, 140), 1: st(149, 155, 149, 149), 2: st(149, 140, 149, 130)},
                 st(447, 455, 447, 419))["판정"] == "검증 판에서 Greedy보다 낫다"
    assert judge({0: st(149, 170, 149, 140), 1: st(149, 148, 149, 149), 2: st(149, 140, 149, 130)},
                 st(447, 458, 447, 419))["판정"].startswith("합에서는 낫지만")
    assert judge({0: st(149, 150, 149, 160), 1: st(149, 148, 149, 149), 2: st(149, 140, 149, 130)},
                 st(447, 438, 447, 439))["판정"] == "Greedy보다 낫지 않다"
