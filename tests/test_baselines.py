import numpy as np
import pytest

from ariadne_nav.agents.escape_count import EscapeCount
from ariadne_nav.agents.greedy import Greedy
from ariadne_nav.config import load_config
from ariadne_nav.core.world import Outcome, PublicView, World
from ariadne_nav.env.ariadne_env import AriadneEnv
from ariadne_nav.env.candidates import SpacedCandidates
from ariadne_nav.env.observation import ObservationBuilder
from ariadne_nav.eval.runner import SURVIVAL_METHODS as METHODS, evaluate, play
from ariadne_nav.eval.seeds import check_dev_seeds, eval_seeds


def fake_view(size, pos, **fields):
    zeros = np.zeros((size, size), dtype=np.float32)
    base = dict(
        t=0, stage=0, num_stages=1, pos=pos, hp=100.0, max_hp=100.0, time_left_frac=1.0,
        point_prob=zeros.copy(), point_confirmed=zeros.astype(bool), field_estimate=zeros.copy(),
        damage_intensity=zeros.copy(), exposure=zeros.copy(), safe_now=~zeros.astype(bool),
        safe_next=~zeros.astype(bool), view=zeros.astype(bool), visited=zeros.astype(bool), goal=None,
        deadline_ticks=100,
    )
    base.update(fields)
    return PublicView(**base)


def info_for(view, cells):
    cells = np.array(cells)
    size = view.point_prob.shape[0]
    return {
        "view": view,
        "candidates": cells,
        "action_mask": np.ones(len(cells), dtype=bool),
        "move_cost": np.ones((size, size), dtype=np.float32),
    }


def test_greedy_prefers_low_risk_then_near():
    view = fake_view(20, (10, 10))
    view.point_prob[5, 5] = 0.3
    info = info_for(view, [(5, 5), (10, 17), (10, 13)])
    assert Greedy(load_config("debug_minefield")).act({}, info) == 2


def test_greedy_heads_for_the_goal_in_goal_mode():
    view = fake_view(20, (10, 10), goal=(1, 1))
    info = info_for(view, [(10, 12), (4, 4)])
    assert Greedy(load_config("debug_minefield")).act({}, info) == 1


def wall_info():
    """왼쪽에 후보 세 개가 뭉친 구역, 오른쪽에 혼자 갇힌 후보가 있다."""
    view = fake_view(21, (10, 10))
    view.point_prob[:, 15] = 1.0
    view.point_prob[:, 5] = 0.0
    return view, info_for(view, [(10, 18), (10, 12), (6, 10), (14, 10)])


def test_escape_count_counts_only_safe_routes():
    cfg = load_config("debug_minefield")
    view, info = wall_info()
    counts, arrive, _ = EscapeCount(cfg, 1).counts(info)
    assert counts[0] == 0
    assert np.isinf(arrive[0])
    assert (counts[1:] == 2).all()


def test_escape_count_avoids_the_trapped_candidate():
    cfg = load_config("debug_minefield")
    _, info = wall_info()
    assert EscapeCount(cfg, 1).act({}, info) != 0


def test_two_steps_see_further_than_one():
    cfg = load_config("debug_minefield", {"escape": {"hop_ticks": 6}})
    view = fake_view(30, (1, 1))
    info = info_for(view, [(1, 3), (1, 8), (1, 13), (1, 18)])
    one, _, _ = EscapeCount(cfg, 1).counts(info)
    two, _, _ = EscapeCount(cfg, 2).counts(info)
    assert one.tolist() == [1, 2, 2, 1]
    assert two.tolist() == [2, 3, 3, 2]


def test_center_goes_to_the_middle_of_the_next_zone():
    from ariadne_nav.agents.center import Center

    safe_next = np.zeros((20, 20), dtype=bool)
    safe_next[8:13, 8:13] = True
    view = fake_view(20, (1, 1), safe_next=safe_next)
    info = info_for(view, [(8, 8), (10, 10), (12, 8)])
    assert Center(load_config("debug_minefield")).act({}, info) == 1


def test_escape_count_rejects_other_depths():
    with pytest.raises(ValueError):
        EscapeCount(load_config("debug_minefield"), 3)


def test_late_candidates_lose_to_ones_in_time():
    cfg = load_config("debug_minefield")
    view = fake_view(30, (1, 1), deadline_ticks=5)
    info = info_for(view, [(1, 25), (1, 4)])
    assert EscapeCount(cfg, 1).act({}, info) == 1


@pytest.mark.parametrize("method", ["greedy", "escape_k1", "escape_k2"])
def test_decisions_ignore_hidden_truth(method):
    """숨은 지뢰만 다르면 발견하기 전까지 고르는 후보가 같아야 한다."""
    from ariadne_nav.eval.runner import make_agent

    cfg = load_config("debug_minefield")
    for seed in range(1000, 1006):
        a, b = AriadneEnv("debug_minefield"), AriadneEnv("debug_minefield")
        obs_a, info_a = a.reset(seed=seed)
        obs_b, info_b = b.reset(seed=seed)
        layer = b.world.layers[0]
        layer.truth[layer.truth & (layer.prior == 0.0)] = False
        agent_a, agent_b = make_agent(method, cfg, seed), make_agent(method, cfg, seed)
        done = False
        while not done:
            act_a, act_b = agent_a.act(obs_a, info_a), agent_b.act(obs_b, info_b)
            assert act_a == act_b
            obs_a, _, done_a, _, info_a = a.step(act_a)
            obs_b, _, done_b, _, info_b = b.step(act_b)
            done = done_a or done_b
            if a.world.pos != b.world.pos or a.world.layers[0].belief.confirmed.sum() != layer.belief.confirmed.sum():
                break


def test_all_methods_run_on_the_same_maps():
    episodes = evaluate("debug_minefield", METHODS, range(1000, 1004), workers=1)
    assert len(episodes) == len(METHODS) * 4
    oracle = {e.seed: e for e in episodes if e.method == "oracle"}
    for e in episodes:
        if e.success:
            assert oracle[e.seed].success


def test_worker_count_does_not_change_results():
    one = evaluate("debug_minefield", ["greedy"], range(1000, 1006), workers=1)
    two = evaluate("debug_minefield", ["greedy"], range(1000, 1006), workers=2)
    assert [(e.seed, e.outcome, e.ticks, e.dead_tick) for e in one] == [(e.seed, e.outcome, e.ticks, e.dead_tick) for e in two]


def test_evaluation_seeds_are_fixed():
    cfg = load_config("debug_minefield")
    seeds = eval_seeds(cfg)
    assert seeds[0] == 900000 and len(seeds) == 200


def test_overlapping_seeds_raise_an_error():
    cfg = load_config("debug_minefield")
    check_dev_seeds(range(100), cfg)
    with pytest.raises(ValueError):
        check_dev_seeds([5, 900010], cfg)
    # v2 평가 시드도 막는다 (점검 보고서 R07)
    with pytest.raises(ValueError):
        check_dev_seeds([910000, 910199], cfg)


def test_success_needs_the_last_circle():
    episode, env, _ = play("debug_minefield", "greedy", 1000)
    if episode.success:
        assert env.world.zone.current_mask(env.world.t)[env.world.pos]


def test_deadline_is_public_and_counts_down():
    w = World(load_config("debug_minefield"), 1)
    assert w.public_view().deadline_ticks == 20
    w.tick()
    assert w.public_view().deadline_ticks == 19
