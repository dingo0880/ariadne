"""Step 5 PPO 학습. 학습 시나리오(후퇴/전진, 방사능, CQB)를 섞어서 배운다.

실행 (PC, 판 캐시를 먼저 만든다):
  python -m ariadne_nav.rl.train --run-seed 0 --pilot            # 시범 학습 (설정의 pilot_steps)
  python -m ariadne_nav.rl.train --run-seed 0 --steps 3000000    # 본 학습

추출기 분리 짧은 비교 실험 (11/11): 세 조건이 같은 학습 전 모델에서 시작한다.
  python -m ariadne_nav.rl.train --config ppo_path_risk --name split_A_shared --steps 400000 --save-every 50000       --probe --init-from outputs/rl/ppo_path_risk_seed0/initial.zip
  --init-from: 저장본의 가중치를 복사한 뒤 학습 시드로 난수를 다시 맞춘다 (rl/probe.py copy_initial)
  --probe: 갱신마다 기울기·자르기·eps·파라미터 변화를 probe_steps.csv, probe_rollouts.csv에 남긴다

최근 이동 기록 짧은 실험 (11/24): 후보 특징이 2개 늘어서 새 입력의 가중치만 0으로 둔다.
  python -m ariadne_nav.rl.train --config ppo_split_recent --name split_E_recent_seed0 --steps 400000 --save-every 50000       --probe --init-from outputs/rl/ppo_path_risk_seed0/initial.zip --init-pad-new-inputs

학습 시드 비교 (11/25): 시드 s마다 시드 0과 같은 방식으로 학습 전 모델을 만들고, B와 E가 거기서 같이 출발한다.
  python -m ariadne_nav.rl.train --config ppo_path_risk --run-seed 1 --name init_path_risk_seed1 --init-only
  python -m ariadne_nav.rl.train --config ppo_split --run-seed 1 --name split_B_separate_seed1 --steps 400000 --save-every 50000       --probe --init-from outputs/rl/init_path_risk_seed1/initial.zip
  python -m ariadne_nav.rl.train --config ppo_split_recent --run-seed 1 --name split_E_recent_seed1 --steps 400000 --save-every 50000       --probe --init-from outputs/rl/init_path_risk_seed1/initial.zip --init-pad-new-inputs

체력 변화 입력 실험 H (11/26): self 맨 뒤에 직전 판단 대비 체력 변화가 붙어 그 입력의 가중치만 0으로 둔다.
  python -m ariadne_nav.rl.train --config ppo_split_hpchange --run-seed 1 --name split_H_hpchange_seed1 --steps 400000 --save-every 50000       --probe --init-from outputs/rl/init_path_risk_seed1/initial.zip --init-pad-new-inputs
  (시드 0은 --init-from outputs/rl/ppo_path_risk_seed0/initial.zip. B 시드 0과 같다)

결과: outputs/rl/<이름>/
  checkpoints/ppo_<판단 수>_steps.zip  중간 저장본 (검증 판으로 고른다: eval/step5.py select)
  final.zip                           마지막 저장본
  progress.csv                        sb3 학습 기록 (손실, 시나리오별 최근 성공률 등)
  episodes.csv                        학습 중 끝난 판마다 시나리오, 시드, 끝, 틱, 보상
  run.json                            설정, 버전, 장치, 걸린 시간
"""

from __future__ import annotations

import argparse
import csv
import os
import platform
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

from ariadne_nav.rl import board_cache
from ariadne_nav.rl.mixed_env import MixedScenarioEnv
from ariadne_nav.rl.policy import CandidatePolicy
from ariadne_nav.rl.probe import ProbedMaskablePPO, copy_initial
from ariadne_nav.rl.settings import load_rl_config, seed_range
from ariadne_nav.rl.run_artifacts import code_version, create_run_directory, write_json_atomic

OUTPUT = Path(__file__).resolve().parents[2] / "outputs" / "rl"
# 이어 학습(--resume) 구간의 난수 시드 = 학습 시드 + 이 값 (11/27). 같은 시드로 다시 시작하면 학습 판과 행동 뽑기가
# 첫 구간과 같은 순서로 되풀이되므로 다른 난수를 쓴다. 끊기지 않은 학습의 난수를 그대로 잇는 것은 불가능하다
# (환경 난수는 하위 프로세스에 있고 저장되지 않는다).
RESUME_SEED_OFFSET = 1000


def load_for_resume(algo, path: Path, env, device: str, seed: int):
    """저장본 전체(가중치, 옵티마이저 상태, 판단 수, 갱신 수)를 불러와 이어 학습할 모델을 만든다 (11/27)."""
    model = algo.load(str(path), env=env, device=device)
    model.set_random_seed(seed)
    return model


def remaining_steps(target: int, done: int) -> int:
    """목표 판단 수까지 남은 판단 수. sb3는 reset_num_timesteps=False이면 이 값에 지금 판단 수를 더한다."""
    if target <= done:
        raise SystemExit(f"목표 판단 수({target})가 이미 학습한 판단 수({done}) 이하입니다")
    return target - done


def make_env(cfg: dict[str, Any], seeds: dict[str, list[int]], verdicts: dict[str, dict]):
    def _init() -> MixedScenarioEnv:
        return MixedScenarioEnv(cfg["train_scenarios"], seeds, cfg.get("overrides"), verdicts)

    return _init


class EpisodeLog(BaseCallback):
    """끝난 판을 기록하고 시나리오별 최근 성공률을 학습 기록에 남긴다."""

    def __init__(self, path: Path, scenarios: list[str], window: int = 200):
        super().__init__()
        self.path = path
        self.recent = {s: deque(maxlen=window) for s in scenarios}
        self.reward = np.zeros(0)

    def _on_training_start(self) -> None:
        self.file = self.path.open("w", newline="", encoding="utf-8")
        self.writer = csv.writer(self.file)
        self.writer.writerow(["timesteps", "scenario", "seed", "outcome", "ticks", "reward"])
        self.reward = np.zeros(self.training_env.num_envs)

    def _on_step(self) -> bool:
        self.reward += self.locals["rewards"]
        for i, (info, done) in enumerate(zip(self.locals["infos"], self.locals["dones"])):
            if not done:
                continue
            self.writer.writerow([self.num_timesteps, info["scenario"], info["board_seed"], info["outcome"], info["t"], f"{self.reward[i]:.3f}"])
            self.recent[info["scenario"]].append(info["outcome"] == "SUCCESS")
            self.reward[i] = 0.0
        if self.n_calls % 64 == 0:
            self.file.flush()
            for name, done in self.recent.items():
                if done:
                    self.logger.record(f"success/{name}", float(np.mean(done)))
        return True

    def _on_training_end(self) -> None:
        self.close()

    def close(self) -> None:
        file = getattr(self, "file", None)
        if file is not None and not file.closed:
            file.close()


class WallClock(BaseCallback):
    """정한 시간이 지나면 학습을 멈춘다. 마지막 저장본은 그대로 남는다."""

    def __init__(self, hours: float | None):
        super().__init__()
        self.limit = hours * 3600 if hours else None
        self.start = time.perf_counter()

    def _on_step(self) -> bool:
        return self.limit is None or time.perf_counter() - self.start < self.limit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="ppo_main")
    parser.add_argument("--run-seed", type=int, default=0)
    parser.add_argument("--pilot", action="store_true", help="설정의 pilot_steps만큼만 돌려 속도를 잰다")
    parser.add_argument("--steps", type=int, default=None, help="학습할 판단 수")
    parser.add_argument("--envs", type=int, default=None)
    parser.add_argument("--max-hours", type=float, default=None)
    parser.add_argument("--name", default=None)
    parser.add_argument("--save-every", type=int, default=None, help="중간 저장 간격 (판단 수). 없으면 설정값")
    parser.add_argument("--init-from", type=Path, default=None, help="학습 전 가중치를 이 저장본에서 복사한다")
    parser.add_argument("--init-pad-new-inputs", action="store_true",
                        help="--init-from 저장본보다 입력(후보 특징, self)이 많으면 새 입력의 가중치를 0으로 둔다 (11/24, 11/26)")
    parser.add_argument("--probe", action="store_true", help="갱신마다 기울기·파라미터 변화를 기록한다")
    parser.add_argument("--init-only", action="store_true",
                        help="학습 전 모델(initial.zip)만 만들고 학습하지 않는다 (11/25 학습 시드 비교에서 시드마다 같은 출발점을 만든다)")
    parser.add_argument("--resume", type=Path, default=None,
                        help="이 저장본(가중치·옵티마이저·판단 수)에서 이어 학습한다. --steps는 목표 총 판단 수다 (11/27)")
    parser.add_argument("--resume-seed-offset", type=int, default=RESUME_SEED_OFFSET,
                        help="이어 학습 구간의 난수 시드 = 학습 시드 + 이 값. 끊긴 학습을 다시 이을 때는 앞 구간과 다른 값을 준다 (11/28)")
    args = parser.parse_args()
    if args.resume is not None:
        if args.init_from is not None or args.init_only or args.pilot:
            raise SystemExit("--resume은 --init-from, --init-only, --pilot과 같이 쓸 수 없습니다")
        if not args.resume.exists():
            raise SystemExit(f"--resume 저장본이 없습니다: {args.resume}")

    cfg = load_rl_config(args.config)
    run = cfg["run"]
    steps = args.steps if args.steps is not None else (int(run["pilot_steps"]) if args.pilot else run.get("total_steps"))
    if args.init_only:
        steps = 0
    elif steps is None or int(steps) <= 0:
        raise SystemExit("학습 길이가 정해지지 않았습니다. --pilot 또는 --steps를 주세요")
    n_envs = args.envs if args.envs is not None else (run.get("envs") or max(1, (os.cpu_count() or 2) - 1))
    if n_envs < 1 or args.run_seed < 0 or (args.max_hours is not None and args.max_hours <= 0):
        raise SystemExit("envs와 max-hours는 양수, run-seed는 0 이상이어야 합니다")
    save_every = int(args.save_every if args.save_every is not None else run["save_every"])
    if save_every <= 0:
        raise SystemExit("save-every는 양수여야 합니다")
    if args.init_pad_new_inputs and args.init_from is None:
        raise SystemExit("--init-pad-new-inputs는 --init-from과 같이 줘야 합니다")
    if args.init_from is not None and not args.init_from.exists():
        raise SystemExit(f"--init-from 저장본이 없습니다: {args.init_from}")
    name = args.name or f"{args.config}_seed{args.run_seed}" + ("_pilot" if args.pilot else "")

    train = seed_range(cfg, "train")
    verdicts = {s: board_cache.load(s) for s in cfg["train_scenarios"]}
    seeds = {s: board_cache.usable_seeds(verdicts[s], train) for s in cfg["train_scenarios"]}
    # 학습 판 시드만 넘긴다. 검증·시험 판은 학습 프로세스에 들어가지 않는다.
    verdicts = {s: {k: v for k, v in verdicts[s].items() if k in train} for s in verdicts}

    out = create_run_directory(OUTPUT, name)
    info: dict[str, Any] = {
        "code_version": code_version(),
        "status": "preparing",
        "engine_hash": board_cache.engine_hash(),
        "config": cfg,
        "run_seed": args.run_seed,
        "steps": steps,
        "envs": n_envs,
        "save_every": save_every,
        "probe": bool(args.probe),
        "train_boards": {s: len(v) for s, v in seeds.items()},
        "cpu_count": os.cpu_count(),
        "machine": platform.platform(),
        "versions": {"torch": torch.__version__, "numpy": np.__version__},
    }
    write_json_atomic(out / "run.json", info)
    vec = None
    model = None
    episode_log = EpisodeLog(out / "episodes.csv", cfg["train_scenarios"])
    started = time.perf_counter()
    try:
        vec = VecMonitor(SubprocVecEnv([make_env(cfg, seeds, verdicts) for _ in range(n_envs)]))
        algo = ProbedMaskablePPO if args.probe else MaskablePPO
        policy_class = CandidatePolicy
        if cfg.get("algo", "maskable") == "recurrent":
            # LSTM 정책 L (11/29). 마스크는 관측으로 받는다 (rl/recurrent.py)
            from sb3_contrib import RecurrentPPO

            from ariadne_nav.rl.recurrent import RecurrentCandidatePolicy

            if args.probe or args.resume is not None:
                raise SystemExit("LSTM 정책은 --probe, --resume을 아직 지원하지 않습니다")
            algo, policy_class = RecurrentPPO, RecurrentCandidatePolicy
        elif cfg.get("algo", "maskable") != "maskable":
            raise SystemExit(f"알 수 없는 algo: {cfg.get('algo')}")
        if args.resume is not None:
            seed = args.run_seed + args.resume_seed_offset
            model = load_for_resume(algo, args.resume, vec, run.get("device", "auto"), seed)
            info["resume"] = {"source": str(args.resume), "num_timesteps": int(model.num_timesteps),
                              "n_updates": int(model._n_updates), "seed": seed}
        else:
            model = algo(
                policy_class, vec, policy_kwargs={"network": cfg["network"]}, seed=args.run_seed,
                device=run.get("device", "auto"), verbose=1, **cfg["ppo"],
            )
        model.set_logger(configure(str(out), ["stdout", "csv"]))
        if args.probe:
            model.probe_dir = out
        if args.init_from is not None:
            # 같은 학습 전 모델에서 시작한다 (11/11). 복사한 뒤 난수를 학습 시드로 다시 맞춰서,
            # 조건마다 신경망을 만들며 쓴 난수 양이 달라도 학습 중 난수(판 고르기, 행동 뽑기, 미니배치)가 같게 시작한다.
            info["init"] = copy_initial(model.policy, args.init_from, pad_new_inputs=args.init_pad_new_inputs)
            model.set_random_seed(args.run_seed)
        # 학습 전 모델을 그대로 남긴다 (미학습 모델과 비교할 때 쓴다, 11/10). 난수를 쓰지 않아 학습에 영향이 없다.
        # 이어 학습이면 불러온 저장본이 그대로 저장된다 (이어 받은 시점의 모델).
        model.save(str(out / "initial"))
        info.update(device=str(model.device), gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
        if args.init_only:
            info["status"] = "initial_only"
        else:
            info["status"] = "running"
            write_json_atomic(out / "run.json", info)
            callbacks = CallbackList([
                CheckpointCallback(max(save_every // n_envs, 1), str(out / "checkpoints"), name_prefix="ppo"),
                episode_log, WallClock(args.max_hours),
            ])
            if args.resume is not None:
                model.learn(total_timesteps=remaining_steps(int(steps), int(model.num_timesteps)), callback=callbacks,
                            reset_num_timesteps=False)
            else:
                model.learn(total_timesteps=int(steps), callback=callbacks)
            model.save(str(out / "final"))
            info["status"] = "complete"
    except BaseException as exc:
        info.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                    error={"type": type(exc).__name__, "message": str(exc)})
        if model is not None and isinstance(exc, KeyboardInterrupt):
            try:
                model.save(str(out / "interrupted"))
            except Exception as recovery_error:
                info["recovery_error"] = str(recovery_error)
        raise
    finally:
        try:
            try:
                episode_log.close()
            finally:
                if vec is not None:
                    vec.close()
        finally:
            elapsed = max(time.perf_counter() - started, 1e-9)
            done = int(model.num_timesteps) if model is not None else 0
            info.update(seconds=round(elapsed, 1), done_steps=done, steps_per_second=round(done / elapsed, 1))
            write_json_atomic(out / "run.json", info)

    elapsed = time.perf_counter() - started
    print(f"끝: {model.num_timesteps} 판단, {elapsed / 60:.1f}분, 초당 {model.num_timesteps / elapsed:.1f} 판단 → {out}")


if __name__ == "__main__":
    main()
