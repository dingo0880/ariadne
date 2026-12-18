"""학습 안전장치와 관측 보강 (11/7 Codex 수정본에서 합침): 도착 직후 남은 여유, 엔진 지문 캐시,
덮어쓰기 금지, 원자적 기록, 입력 검사, 작은 info의 경과 틱."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ariadne_nav.core.moves import MoveGraph
from ariadne_nav.env.ariadne_env import AriadneEnv
from ariadne_nav.rl import board_cache, run_artifacts
from ariadne_nav.rl.mixed_env import MixedScenarioEnv
from ariadne_nav.rl.settings import seed_range

QUIET = {"hazards": [], "board": {"size": 32}, "zone": {"type": "none"}, "max_ticks": 30,
         "obs": {"candidate_features": True}, "action": {"replan_every": 1}}


def test_arrived_waypoint_carry_is_observable_and_changes_the_next_step():
    states = []
    for budget in (0.0, 0.5):
        env = AriadneEnv("debug_minefield", QUIET)
        env.reset(seed=2)
        world = env.world
        world.pos, world.path, world.budget = (16, 16), [], budget
        world.board.move_cost[:] = 1.5
        world.known_cost = world.board.move_cost
        world.graph = MoveGraph(world.board.move_cost)
        obs, _ = env._observe()
        env._cells[:] = [16, 17]
        env._mask[:] = True
        env.step(0)
        states.append((obs, world.pos))
    assert states[0][1] == (16, 16) and states[1][1] == (16, 17)
    assert all(np.array_equal(states[0][0][k], states[1][0][k]) for k in ("global", "local", "vector"))
    assert not np.array_equal(states[0][0]["self"], states[1][0]["self"])


def _cache(root: Path, metadata: dict) -> None:
    (root / "cqb.csv").write_text("seed,attempt,row,col,seconds\n7,0,1,1,0.0\n", encoding="utf-8")
    (root / "cqb.json").write_text(json.dumps(metadata), encoding="utf-8")


def test_stale_engine_cache_is_rejected_without_touching_saved_rows(tmp_path, monkeypatch):
    _cache(tmp_path, board_cache.cache_metadata("cqb"))
    before = (tmp_path / "cqb.csv").read_bytes()
    monkeypatch.setattr(board_cache, "engine_hash", lambda: "different-implementation")
    with pytest.raises(ValueError, match="engine_hash"):
        board_cache.load("cqb", tmp_path)
    assert (tmp_path / "cqb.csv").read_bytes() == before


def test_legacy_yaml_only_cache_does_not_bypass_engine_validation(tmp_path):
    _cache(tmp_path, {"scenario": "cqb", "config_hash": board_cache.config_hash("cqb")})
    with pytest.raises(ValueError, match="schema"):
        board_cache.load("cqb", tmp_path)


def test_current_engine_cache_loads(tmp_path):
    _cache(tmp_path, board_cache.cache_metadata("cqb"))
    assert board_cache.load("cqb", tmp_path)[7] == board_cache.Verdict(0, (1, 1))


def test_engine_fingerprint_is_portable_but_detects_rule_changes(tmp_path):
    first, second = tmp_path / "a", tmp_path / "b"
    for root, newline in ((first, b"\n"), (second, b"\r\n")):
        (root / "core").mkdir(parents=True)
        for name in ("rng.py", "config.py", "core/moves.py"):
            (root / name).write_bytes(b"value = 1" + newline)
    assert board_cache.engine_hash(first) == board_cache.engine_hash(second)
    (second / "core/moves.py").write_text("value = 2\n", encoding="utf-8")
    assert board_cache.engine_hash(first) != board_cache.engine_hash(second)


def test_empty_or_all_impossible_samples_cannot_start_training_or_selection():
    with pytest.raises(ValueError, match="사용 가능한 판"):
        board_cache.usable_seeds({7: board_cache.Verdict(-1, (-1, -1))}, range(7, 8))
    with pytest.raises(ValueError, match="사용 가능한 판"):
        board_cache.usable_seeds({}, range(0))


@pytest.mark.parametrize("count", [0, -1])
def test_nonpositive_seed_pool_is_rejected(count):
    with pytest.raises(ValueError, match="count"):
        seed_range({"seeds": {"train": {"first": 1000000, "count": count}}}, "train")


def test_existing_model_and_logs_cannot_be_overwritten(tmp_path):
    out = run_artifacts.create_run_directory(tmp_path, "trial")
    assert out.name == "trial"
    model = out / "final.zip"
    model.write_bytes(b"saved-baseline-model")
    with pytest.raises(FileExistsError):
        run_artifacts.create_run_directory(tmp_path, "trial")
    assert model.read_bytes() == b"saved-baseline-model"


@pytest.mark.parametrize("name", ["../baseline", "..\\baseline", "C:\\baseline", "", ".", ".."])
def test_run_names_cannot_escape_the_output_directory(tmp_path, name):
    with pytest.raises(ValueError):
        run_artifacts.create_run_directory(tmp_path, name)


def test_failed_metadata_write_preserves_previous_valid_json(tmp_path, monkeypatch):
    target = tmp_path / "run.json"
    run_artifacts.write_json_atomic(target, {"status": "running"})
    def partial_write(*args, **kwargs):
        args[1].write("broken{")
        raise OSError("simulated interrupted write")
    monkeypatch.setattr(run_artifacts.json, "dump", partial_write)
    with pytest.raises(OSError):
        run_artifacts.write_json_atomic(target, {"status": "complete"})
    assert json.loads(target.read_text(encoding="utf-8")) == {"status": "running"}
    assert not list(tmp_path.glob("*.tmp"))


def test_reset_cannot_inject_a_board_outside_its_seed_pool():
    env = MixedScenarioEnv(["debug_minefield"], {"debug_minefield": [10]}, QUIET)
    with pytest.raises(ValueError, match="허용 시드"):
        env.reset(options={"board_seed": 900000})
    with pytest.raises(ValueError, match="허용되지 않은 시나리오"):
        env.reset(options={"scenario": "fire", "board_seed": 10})


def test_mixed_environment_reports_actual_elapsed_ticks_with_small_info():
    import pickle
    env = MixedScenarioEnv(["debug_minefield"], {"debug_minefield": [10]}, QUIET)
    _, info = env.reset(seed=0)
    assert info["dt"] == 0 and info["is_success"] is False
    before = env.current.world.t
    env.current._cells[:] = env.current.world.pos
    env.current._mask[:] = True
    _, _, _, _, info = env.step(0)
    assert info["dt"] == env.current.world.t - before == 1
    assert len(pickle.dumps(info)) < 1000
    env.close()


def test_missing_comparison_data_is_reported_before_model_evaluation(tmp_path, monkeypatch):
    from ariadne_nav.eval import step5
    monkeypatch.setattr(step5, "ROOT", tmp_path)
    def forbidden(*args, **kwargs):
        pytest.fail("Expensive model evaluation started before checking input files")
    monkeypatch.setattr(step5, "run_model", forbidden)
    with pytest.raises(FileNotFoundError, match="비교 기준 CSV"):
        step5.test([tmp_path / "best.zip"], "ppo_main", 1, tmp_path / "results")
