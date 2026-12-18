"""최근 이동 기록 실험 평가(eval/step5_recent.py)의 맴돌기 규칙."""

from ariadne_nav.eval.step5_recent import ROLES, Recorder, judge, judge_sampled, loop_flags


def test_loop_rule_matches_the_11_21_definition():
    """2~6번 전 판단 자리에서 1칸 안이고 목표까지 시간이 줄지 않으면 걸린다. 바로 앞 판단은 보지 않는다."""
    h = [(0, (10, 10), 50.0), (8, (10, 18), 45.0), (16, (10, 11), 50.0), (24, (10, 30), 30.0), (32, (10, 31), 29.0)]
    assert loop_flags(h) == [False, False, True, False, False]
    # 제자리에서 다시 고른 것(바로 앞 판단)은 세지 않는다
    assert loop_flags([(0, (5, 5), 9.0), (1, (5, 5), 9.0)]) == [False, False]
    # 목표에 가까워졌으면 같은 자리여도 걸리지 않는다
    assert loop_flags([(0, (5, 5), 9.0), (8, (9, 9), 9.0), (16, (5, 6), 8.0)]) == [False, False, False]
    # 7번 전은 보지 않는다
    far = [(0, (0, 0), 9.0)] + [(8 * i, (0, 10 * i), 9.0) for i in range(1, 7)] + [(56, (0, 0), 9.0)]
    assert loop_flags(far)[-1] is False


def test_recorder_passes_begin_and_act():
    class Inner:
        key = None

        def begin(self, key):
            self.key = key

        def act(self, obs, info):
            return 3

    class View:
        pos = (2, 4)

    inner = Inner()
    rec = Recorder(inner)
    rec.begin(7)
    to_goal = {(2, 4): 12.0}
    assert rec.act({}, {"view": View(), "t": 5, "to_goal": to_goal}) == 3
    assert inner.key == 7 and rec.history == [(5, (2, 4), 12.0)]


def test_judge_needs_all_four_directions():
    def rows(method, outcomes, share):
        return [{"method": method, "outcome": o, "loop_share": str(share), "loop_detected": "False", "half_cells": "20",
                 "decisions": "10"} for o in outcomes]

    b = rows("ppo@B_final_det", ["SUCCESS"] * 5 + ["TIMEOUT"] * 3 + ["DEAD_HAZARD"] * 2, 0.2)
    better = rows("ppo@E_final_det", ["SUCCESS"] * 7 + ["TIMEOUT"] * 1 + ["DEAD_HAZARD"] * 2, 0.1)
    assert judge(b + better)["판정"].startswith("방향이 확인됨")
    deadlier = rows("ppo@E_final_det", ["SUCCESS"] * 6 + ["DEAD_HAZARD"] * 4, 0.1)
    assert judge(b + deadlier)["판정"] == "확인 안 됨"
    assert judge(b) == {}


def test_sampled_judgement_needs_interval_above_zero():
    """비교 전용 판 판정 (11/25): 확률대로 전체 성공 짝 비교의 95% 구간 하한만 본다. 다른 지표·시나리오 줄은 안 본다."""

    def pair(second, lo, scenario="all", measure="성공"):
        return {"first": "ppo@E_final_sample", "second": second, "scenario": scenario, "measure": measure,
                "wins": 30, "losses": 10, "total": 300, "difference": lo + 0.05, "ci_low": lo, "ci_high": lo + 0.1, "p": 0.01}

    noise = [pair("greedy", 0.5, scenario="radiation"), pair("ppo@B_final_sample", 0.5, measure="사망 안 함")]
    both = judge_sampled(noise + [pair("ppo@B_final_sample", 0.01), pair("greedy", 0.002)])
    assert both["판정"].startswith("비교 전용 판에서도")
    assert judge_sampled([pair("ppo@B_final_sample", 0.01), pair("greedy", -0.001)])["판정"] == "B보다 나은 것만 확인됨"
    assert judge_sampled(noise + [pair("ppo@B_final_sample", 0.0), pair("greedy", 0.3)])["판정"] == "확인 안 됨"
    assert judge_sampled([pair("greedy", 0.3)]) == {}
    # 비교 전용 판은 검증 판 기록과 파일 이름이 겹치지 않는다
    assert ROLES["validation"][0] != ROLES["compare"][0]
