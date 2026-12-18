"""Step 5 RL 준비물 중 torch 없이 도는 것: 판 캐시 재생, 후보 특징, 섞은 환경, 시드 범위."""

import numpy as np
import pytest

from ariadne_nav.config import load_config
from ariadne_nav.core.world import World
from ariadne_nav.env.ariadne_env import AriadneEnv
from ariadne_nav.core.moves import MoveGraph
from ariadne_nav.env.candidate_obs import NUM_CANDIDATE_FEATURES, NUM_SELF_FEATURES
from ariadne_nav.rl import board_cache
from ariadne_nav.rl.board_cache import ReplayWorld, Verdict, same_world
from ariadne_nav.rl.mixed_env import LIGHT_INFO, MixedScenarioEnv
from ariadne_nav.rl.settings import check_seed_ranges, load_rl_config, seed_range
from tests.test_no_leak import _goal_cfg, _hidden_kinds

RL = {"obs": {"candidate_features": True}}


# 판 캐시 ---------------------------------------------------------------------------


@pytest.mark.parametrize("scenario,seed", [("cqb", 5), ("fire", 3), ("radiation", 1), ("retreat", 2)])
def test_replayed_board_is_the_real_board(scenario, seed):
    cfg = load_config(scenario)
    real = World(cfg, seed)
    replay = ReplayWorld(cfg, seed, Verdict(real.rerolls, real.pos))
    assert same_world(real, replay) == []


@pytest.mark.slow
def test_replay_jumps_straight_to_the_rebuilt_board():
    """판을 다시 만든 시드도 재생하면 같은 판이 나온다."""
    cfg = load_config("fire")
    for seed in range(60):
        real = World(cfg, seed)
        if real.rerolls > 0:
            break
    else:
        pytest.skip("판을 다시 만든 시드가 없다")
    assert same_world(real, ReplayWorld(cfg, seed, Verdict(real.rerolls, real.pos))) == []


def test_wrong_verdict_is_an_error():
    cfg = load_config("cqb")
    real = World(cfg, 5)
    wall = tuple(int(x) for x in np.argwhere(~real.reachable)[0])
    with pytest.raises(RuntimeError):
        ReplayWorld(cfg, 5, Verdict(real.rerolls, wall))


def test_cache_build_and_load(tmp_path):
    board_cache.build(["cqb"], range(7, 9), workers=1, root=tmp_path)
    verdicts = board_cache.load("cqb", tmp_path)
    for seed in (7, 8):
        real = World(load_config("cqb"), seed)
        assert verdicts[seed] == Verdict(real.rerolls, real.pos)
    # 이미 기록한 시드는 다시 돌리지 않는다
    board_cache.build(["cqb"], range(7, 10), workers=1, root=tmp_path)
    lines = (tmp_path / "cqb.csv").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 + 3
    assert board_cache.usable_seeds(board_cache.load("cqb", tmp_path), range(7, 10)) == [7, 8, 9]
    with pytest.raises(ValueError):
        board_cache.usable_seeds(verdicts, range(7, 12))


# 후보 특징 -------------------------------------------------------------------------


def test_baseline_observation_is_unchanged():
    env = AriadneEnv("cqb")
    assert set(env.observation_space.spaces) == {"global", "local", "vector"}
    obs, _ = env.reset(seed=3)
    assert set(obs) == {"global", "local", "vector"}


@pytest.mark.parametrize("scenario", ["cqb", "fire", "radiation"])
def test_candidate_features_fit_the_space(scenario):
    env = AriadneEnv(scenario, RL)
    obs, info = env.reset(seed=4)
    assert obs["cand"].shape == (env.num_candidates, NUM_CANDIDATE_FEATURES)
    assert obs["self"].shape == (NUM_SELF_FEATURES,)
    for _ in range(6):
        assert env.observation_space.contains(obs)
        assert np.array_equal(obs["cand"][:, 0] > 0, info["action_mask"])
        assert np.array_equal(env.action_masks(), info["action_mask"])
        # 첫 후보는 항상 목표다
        assert obs["cand"][0, 1] == 1.0
        obs, _, done, _, info = env.step(int(np.flatnonzero(info["action_mask"])[-1]))
        if done:
            break


def test_candidate_features_do_not_change_the_board_or_the_baselines():
    from ariadne_nav.eval.runner import play

    plain, _, _ = play("cqb", "greedy", 11)
    with_features, _, _ = play("cqb", "greedy", 11, RL)
    assert (plain.outcome, plain.ticks, plain.hp) == (with_features.outcome, with_features.ticks, with_features.hp)


@pytest.mark.parametrize("kind", ["ambush", "chemical", "drones"])
@pytest.mark.parametrize("seed", range(3))
def test_candidate_features_ignore_hidden_truth(kind, seed):
    """숨은 위협의 위치만 다른 두 판은 무언가 발견하기 전까지 후보 특징이 같아야 한다."""
    cfg = _goal_cfg(_hidden_kinds()[kind])
    cfg["obs"]["candidate_features"] = True
    envs = []
    for hidden in (3000 + seed, 4000 + seed):
        env = AriadneEnv("retreat", RL)
        env.cfg = cfg
        env.reset(seed=seed, options={"hidden_seed": hidden})
        envs.append(env)
    a, b = envs
    compared = 0
    for tick in range(40):
        obs_a, _ = a._observe()
        obs_b, _ = b._observe()
        for key in ("cand", "cand_pos", "self"):
            assert np.array_equal(obs_a[key], obs_b[key]), f"{tick}틱 {key}가 다르다"
        compared += 1
        if a.world.done or b.world.done:
            break
        if tick % 8 == 0:
            a.world.set_subgoal(a.world.goal)
            b.world.set_subgoal(b.world.goal)
        ev_a, ev_b = a.world.tick(), b.world.tick()
        heard = any(
            getattr(l, "belief", None) is not None and hasattr(l.belief, "tracks") and l.belief.prob.max() > 0.0
            for l in (*a.world.layers, *b.world.layers)
        )
        if ev_a.discovered or ev_b.discovered or ev_a.damage != ev_b.damage or a.world.done or b.world.done or heard:
            break
    assert compared >= 1


QUIET = {"hazards": [], "board": {"size": 32}, "zone": {"type": "none"}, "max_ticks": 30}


def test_position_is_in_the_observation():
    """보고서 R01 재현: 위치만 다르고 지도·벡터가 똑같은 두 상태를 정책이 구별해야 한다."""
    flat = {**QUIET, **RL, "mode": "goal", "board": {"size": 64}, "action": {"reach_m": 120.0},
            "terrain": {"water_frac": 0.0, "forest_frac": 0.0, "relief_m": 0.0, "road_spacing_m": 0.0},
            "sight": {"terrain_sight_m": 600.0}, "goal": {"min_distance_m": 10.0}}
    env = AriadneEnv("debug_minefield", flat)
    env.reset(seed=1)
    w = env.world
    w.goal = (5, 32)
    w.visited[:] = True
    seen = []
    for pos in ((32, 24), (32, 40)):
        w.pos = pos
        w.view = w.viewshed.compute(w.pos)
        env.candidates = env._make_candidates()
        obs, info = env._observe()
        seen.append(({k: v.copy() for k, v in obs.items()}, info["candidates"].copy()))
    (a, cells_a), (b, cells_b) = seen
    assert all(np.array_equal(a[k], b[k]) for k in ("global", "local", "vector"))
    assert not np.array_equal(cells_a, cells_b)
    # 늘린 관측에서는 내 위치와 후보의 방향이 다르다
    assert not np.array_equal(a["self"][:2], b["self"][:2])
    assert not np.array_equal(a["cand"][:, 8:10], b["cand"][:, 8:10])


def test_step_progress_is_in_the_observation():
    """보고서 R02 재현: 쌓은 이동 여유만 다르면 다음 이동이 달라지므로 관측도 달라야 한다."""
    seen = []
    for budget in (0.0, 1.0):
        env = AriadneEnv("debug_minefield", {**QUIET, **RL, "action": {"replan_every": 1}})
        env.reset(seed=2)
        w = env.world
        w.pos, w.path, w.budget = (16, 16), [(16, 17)], budget
        w.board.move_cost[:] = 1.5
        w.known_cost = w.board.move_cost
        w.graph = MoveGraph(w.board.move_cost)
        obs, _ = env._observe()
        env._cells[:] = [16, 17]
        env._mask[:] = True
        env.step(0)
        seen.append((obs["self"].copy(), w.pos))
    (first, pos_a), (second, pos_b) = seen
    assert pos_a != pos_b
    assert first[2] == 0.0 and second[2] == 1.0  # 걸음 도중
    assert first[3] == 0.0 and second[3] == pytest.approx(1.0 / 1.5)  # 쌓은 여유
    assert second[4:7].tolist() == [0.0, 1.0, 0.0]  # 오른쪽으로 걷는 중


# 섞은 환경과 설정 --------------------------------------------------------------------


def _verdicts(scenario, seeds):
    cfg = load_config(scenario)
    out = {}
    for seed in seeds:
        w = World(cfg, seed)
        out[seed] = Verdict(w.rerolls, w.pos)
    return out


def test_mixed_env_draws_boards_and_sends_light_info():
    seeds = {"cqb": [21, 22], "fire": [31, 32]}
    verdicts = {s: _verdicts(s, v) for s, v in seeds.items()}
    env = MixedScenarioEnv(["cqb", "fire"], seeds, RL, verdicts)
    picked = set()
    obs, info = env.reset(seed=0)
    for _ in range(12):
        picked.add((info["scenario"], info["board_seed"]))
        assert info["board_seed"] in seeds[info["scenario"]]
        assert set(info) <= set(LIGHT_INFO) | {"scenario", "board_seed"}
        assert env.observation_space.contains(obs)
        obs, info = env.reset()
    assert {s for s, _ in picked} == {"cqb", "fire"}

    obs, info = env.reset(options={"scenario": "fire", "board_seed": 32})
    assert (info["scenario"], info["board_seed"]) == ("fire", 32)
    assert np.array_equal(env.action_masks(), env.current._mask)
    real = AriadneEnv("fire", RL)
    real_obs, _ = real.reset(seed=32)
    for key in obs:
        assert np.array_equal(obs[key], real_obs[key])


def test_rl_config_uses_the_main_split():
    cfg = load_rl_config()
    assert cfg["train_scenarios"] == ["retreat", "radiation", "cqb"]
    assert cfg["test_scenarios"] == ["cbrn", "urban", "fire"]
    assert seed_range(cfg, "train").start >= 1_000_000


def test_seed_ranges_must_not_touch_eval_or_dev_seeds():
    cfg = load_rl_config()
    for first in (900_100, 909_950, 100):
        bad = {**cfg, "seeds": {**cfg["seeds"], "train": {"first": first, "count": 100}}}
        with pytest.raises(ValueError):
            check_seed_ranges(bad)
    overlap = {**cfg, "seeds": {"train": {"first": 3_000_000, "count": 100}, "validation": {"first": 3_000_050, "count": 100}}}
    with pytest.raises(ValueError):
        check_seed_ranges(overlap)


def test_training_env_passes_the_gymnasium_checker():
    """보고서 R05: 학습 환경은 작은 info만 돌려주므로 표준 검사를 통과해야 한다."""
    from gymnasium.utils.env_checker import check_env

    env = MixedScenarioEnv(["cqb"], {"cqb": [21, 22]}, RL, {"cqb": _verdicts("cqb", [21, 22])})
    check_env(env, skip_render_check=True)


def test_training_env_info_is_small():
    """보고서 R04: 프로세스 사이로 넘기는 info는 작아야 한다 (규칙용 info는 retreat에서 약 18.8MB)."""
    import pickle

    env = MixedScenarioEnv(["retreat"], {"retreat": [5]}, RL, {"retreat": _verdicts("retreat", [5])})
    _, info = env.reset(seed=0)
    assert len(pickle.dumps(info)) < 1000
    _, _, _, _, info = env.step(int(np.flatnonzero(env.action_masks())[0]))
    assert len(pickle.dumps(info)) < 1000


def test_workers_draw_boards_independently():
    """보고서 R08: 프로세스마다 시드를 1씩 다르게 줘도 다음 판이 서로 밀려 겹치지 않는다."""
    pool = list(range(50))
    seeds = {"cqb": pool}
    verdicts = {"cqb": {s: Verdict(0, (0, 0)) for s in pool}}
    drawn = []
    for rank in (100, 101):
        env = MixedScenarioEnv(["cqb"], seeds, RL, verdicts)
        env.envs["cqb"].reset = lambda seed=None, options=None: ({}, {})  # 판을 만들지 않고 뽑기만 본다
        order = [env.reset(seed=rank)[1]["board_seed"]]
        order += [env.reset()[1]["board_seed"] for _ in range(5)]
        drawn.append(order)
    a, b = drawn
    assert a[1:] != b[:-1]  # 시드+1처럼 한 칸 밀린 순서가 아니다


class _Scripted:
    """정해 둔 선택을 차례로 낸다. 평가 코드(runner.play)에 같은 선택을 넣을 때 쓴다."""

    def __init__(self, actions):
        self.actions = list(actions)
        self.i = 0

    def act(self, obs, info):
        action = self.actions[self.i]
        self.i += 1
        return action


@pytest.mark.slow
@pytest.mark.parametrize("scenario,seed", [("cqb", 31), ("fire", 33), ("retreat", 6)])
def test_training_path_matches_evaluation_path(scenario, seed):
    """같은 판·같은 선택이면 학습 경로와 평가 경로가 끝까지 같다 (통합 테스트).

    학습 경로: 섞은 환경 + 판 캐시 재생. 평가 경로: 실제 판 생성 + runner.play (step5가 쓰는 길).
    판단마다 관측·마스크·보상·끝을 비교하고, 마지막에 평가 코드로 같은 선택을 재생한다.
    """
    from ariadne_nav.eval.runner import play

    verdict = _verdicts(scenario, [seed])
    train = MixedScenarioEnv([scenario], {scenario: [seed]}, RL, {scenario: verdict})
    real = AriadneEnv(scenario, RL)
    obs_t, info_t = train.reset(seed=0)
    obs_r, info_r = real.reset(seed=seed)
    actions = []
    for step in range(300):
        for key in obs_r:
            assert np.array_equal(obs_t[key], obs_r[key]), f"{step}번째 판단의 {key}"
        valid = np.flatnonzero(train.action_masks())
        assert np.array_equal(valid, np.flatnonzero(info_r["action_mask"]))
        action = int(valid[(step * 7 + seed) % len(valid)])
        actions.append(action)
        obs_t, r_t, done_t, trunc_t, info_t = train.step(action)
        obs_r, r_r, done_r, trunc_r, info_r = real.step(action)
        assert (r_t, done_t, trunc_t) == (r_r, done_r, trunc_r), f"{step}번째 판단"
        assert (info_t["outcome"], info_t["t"]) == (info_r["outcome"], info_r["t"])
        if done_t:
            break
    assert done_t

    episode, _, _ = play(scenario, "ppo", seed, RL, agent=_Scripted(actions))
    assert (episode.outcome.name, episode.ticks, episode.decisions) == (info_t["outcome"], info_t["t"], len(actions))
    cached, _, _ = play(
        scenario, "ppo", seed, RL, agent=_Scripted(actions),
        world_factory=lambda cfg, s, hidden_seed=None: ReplayWorld(cfg, s, verdict[seed], hidden_seed),
    )
    assert (cached.outcome, cached.ticks, cached.hp) == (episode.outcome, episode.ticks, episode.hp)
