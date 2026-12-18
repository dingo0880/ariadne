"""후보마다 최근 이동 기록 2개 (obs.candidate_recent, 11/24)."""

import numpy as np
import pytest

from ariadne_nav.core.moves import MoveGraph
from ariadne_nav.core.pathing import plan_path
from ariadne_nav.env.ariadne_env import AriadneEnv
from ariadne_nav.env.candidate_obs import (
    NUM_CANDIDATE_FEATURES,
    NUM_PATH_RISK_FEATURES,
    NUM_RECENT_FEATURES,
    chosen_near,
    plan_search,
    visit_trace,
    walked_ahead,
)

RLP = {"obs": {"candidate_features": True, "candidate_path_risk": True}}
RLR = {"obs": {"candidate_features": True, "candidate_path_risk": True, "candidate_recent": True}}
BASE = NUM_CANDIDATE_FEATURES + NUM_PATH_RISK_FEATURES


def test_trace_counts_how_recent_and_how_often():
    """같은 칸에 여러 번 들어가면 더해지고, 오래될수록 옅어진다."""
    tau = 10.0
    visits = [(0, 3), (10, 3), (20, 5)]
    trace = visit_trace(visits, 20, tau, 9)
    assert np.isclose(trace[3], np.exp(-2.0) + np.exp(-1.0))
    assert np.isclose(trace[5], 1.0)
    assert trace[0] == 0.0 and visit_trace([], 5, tau, 9).sum() == 0.0


def test_walked_ahead_looks_only_at_the_first_cells():
    """앞 ahead칸만 본다. 뒤쪽을 밟았어도 앞이 새 길이면 0이다. 제자리는 지금 칸, 갈 수 없으면 0."""
    cost = np.ones((3, 12))
    cost[2, 11] = np.inf
    graph = MoveGraph(cost)
    start = (1, 0)
    search = plan_search(graph, cost, np.zeros_like(cost), 0.0, start)
    width = cost.shape[1]
    trace = np.zeros(cost.size)
    for c in (6, 7, 8):  # 앞 4칸(1~4) 너머만 밟았다
        trace[1 * width + c] = 5.0
    trace[1 * width + 0] = 1.0
    cells = np.array([[1, 10], [1, 0], [2, 11], [1, 3]])
    out = walked_ahead(search, cost, start, cells, trace, ahead=4)
    assert out[0] == 0.0
    assert np.isclose(out[1], 1 - np.exp(-1.0))
    assert out[2] == 0.0
    trace[1 * width + 2] = 2.0  # 앞 3칸 중 하나를 밟았다
    out = walked_ahead(search, cost, start, cells, trace, ahead=4)
    assert np.isclose(out[3], (1 - np.exp(-2.0)) / 3)
    assert np.isclose(out[0], (1 - np.exp(-2.0)) / 4)


def test_chosen_near_uses_distance_and_age():
    cells = np.array([[0, 0], [0, 3], [0, 10]])
    gap = lambda rows, cols, cell: np.hypot(rows - cell[0], cols - cell[1])  # noqa: E731
    out = chosen_near([(0, (0, 1)), (8, (0, 1))], 8, 8.0, cells, 2.0, gap)
    total = np.exp(-1.0) + 1.0
    assert np.isclose(out[0], 1 - np.exp(-total)) and np.isclose(out[1], 1 - np.exp(-total))
    assert out[2] == 0.0
    assert np.array_equal(chosen_near([], 8, 8.0, cells, 2.0, gap), np.zeros(3))


@pytest.mark.parametrize("scenario,seed", [("retreat", 2), ("radiation", 1), ("cqb", 5)])
def test_recent_features_follow_the_walked_path(scenario, seed):
    """앞 열은 경로 위험 관측과 같다. 새 열은 0~1이고, 기록에서 직접 다시 잰 값과 같다."""
    plain = AriadneEnv(scenario, RLP)
    more = AriadneEnv(scenario, RLR)
    obs_p, info = plain.reset(seed=seed)
    obs_m, _ = more.reset(seed=seed)
    tau, ahead = more.recent_tau, more.recent_ahead
    assert obs_m["cand"].shape == (more.num_candidates, BASE + NUM_RECENT_FEATURES)
    assert np.all(obs_m["cand"][:, BASE + 1] == 0.0)  # 아직 고른 적이 없다
    # env의 기록과 따로, 틱마다 위치를 받아 칸에 들어간 때를 센다
    walked: list[tuple[int, tuple[int, int]]] = [(more.world.t, more.world.pos)]

    def record(world):
        if world.pos != walked[-1][1]:
            walked.append((world.t, world.pos))

    more.on_tick = record
    chose: list[tuple[int, tuple[int, int]]] = []
    for step in range(12):
        assert np.array_equal(obs_p["cand"], obs_m["cand"][:, :BASE])
        for key in ("global", "local", "vector", "self", "cand_pos"):
            assert np.array_equal(obs_p[key], obs_m[key])
        assert more.observation_space.contains(obs_m)
        w = more.world
        risk = w.public_view().risk_map()
        for i, cell in enumerate(info["candidates"]):
            target = (int(cell[0]), int(cell[1]))
            seen = lambda c: 1 - np.exp(-sum(np.exp(-(w.t - t) / tau) for t, p in walked if p == c))  # noqa: E731
            if target == w.pos:
                expect = seen(w.pos)
            else:
                path = plan_path(w.known_cost, w.pos, target, risk, w.risk_weight, w.graph)
                expect = float(np.mean([seen(c) for c in path[:ahead]])) if path else 0.0
            assert np.isclose(obs_m["cand"][i, BASE], expect, atol=1e-6)
            near = sum(np.exp(-(w.t - t) / tau) for t, c in chose
                       if more.candidates._gap(np.array([target[0]]), np.array([target[1]]), c)[0] <= more.builder.grid.block)
            assert np.isclose(obs_m["cand"][i, BASE + 1], 1 - np.exp(-near), atol=1e-6)
        # 앞으로 갔다가 되돌아오는 고리를 만든다: 짝수 번째는 마지막 후보, 홀수 번째는 다시 그 앞 자리 쪽 후보
        allowed = np.flatnonzero(info["action_mask"])
        a = int(allowed[-1] if step % 2 == 0 else allowed[len(allowed) // 2])
        chose.append((w.t, (int(info["candidates"][a][0]), int(info["candidates"][a][1]))))
        obs_p, _, done_p, _, _ = plain.step(a)
        obs_m, _, done_m, _, info = more.step(a)
        assert done_p == done_m
        assert [(t, (q // more._width, q % more._width)) for t, q in more._visits] == walked
        if done_m:
            break
    # 후보는 목표 쪽이라 지나온 길을 되밟는 후보가 없을 수 있다. 출발 칸으로 되돌아가는 길을 직접 재면 밟은 길이 보인다.
    if not done_m and walked[-1][1] != walked[0][1]:
        w = more.world
        more._cells = np.array([walked[0][1]])
        search = plan_search(w.graph, w.known_cost, w.public_view().risk_map(), w.risk_weight, w.pos)
        assert more._recent_features(w.public_view(), search)[0, 0] > 0.0


def test_off_keeps_the_old_observation():
    plain = AriadneEnv("radiation", RLP)
    more = AriadneEnv("radiation", RLR)
    obs_p, _ = plain.reset(seed=3)
    obs_m, _ = more.reset(seed=3)
    assert plain.observation_space["cand"].shape == (plain.num_candidates, BASE)
    assert np.array_equal(obs_p["cand"], obs_m["cand"][:, :BASE])
