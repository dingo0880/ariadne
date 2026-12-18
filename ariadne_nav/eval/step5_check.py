"""Step 5 구현 점검. PPO 정책이 거의 균등하게 남은 것이 구현 문제인지 본다.

본 실험의 모델·설정·보상·판은 바꾸지 않는다. 학습 판(1000000번대)만 쓰고 검증·시험 판은 쓰지 않는다.
쉬운 판 점검만 새로 짧게 학습하고, 결과는 outputs/step5_check/에 따로 둔다.

실행 (PC, 순서대로):
  python -m ariadne_nav.eval.step5_check collect   # 학습 판에서 Greedy가 고른 판단을 모은다
  python -m ariadne_nav.eval.step5_check logits    # 학습 전·50만·200만·최종의 후보 점수(로짓) 크기와 분포
  python -m ariadne_nav.eval.step5_check grads     # 짧은 rollout 하나로 층별 기울기 크기
  python -m ariadne_nav.eval.step5_check bc        # 같은 신경망이 Greedy 선택을 지도 학습으로 따라 배우는가
  python -m ariadne_nav.eval.step5_check easy      # 위험이 다 보이는 작은 판(debug_chain)에서 짧은 PPO 학습
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from ariadne_nav.agents.greedy import Greedy
from ariadne_nav.config import load_config
from ariadne_nav.env.ariadne_env import AriadneEnv
from ariadne_nav.eval.step5_diag import _factory, pair, write_rows
from ariadne_nav.rl import board_cache
from ariadne_nav.rl.settings import load_rl_config, seed_range

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "step5_check"
RUN = ROOT / "outputs" / "rl" / "ppo_main_seed0"
MODELS = {
    "학습 전 (재현)": ROOT / "outputs" / "step5_diag" / "ppo_main_seed0" / "untrained_reproduced.zip",
    "50만": RUN / "checkpoints" / "ppo_499950_steps.zip",
    "200만 (고른 저장본)": RUN / "checkpoints" / "ppo_1999800_steps.zip",
    "최종 300만": RUN / "final.zip",
}
OBS_KEYS = ("global", "local", "vector", "self", "cand", "cand_pos")
SAMPLE_SEED = 20261110
# 쉬운 판 점검용 시드. 평가 시드(900000번대)·개발 시드(0~2049)·본 실험 학습·검증 시드(1000000~, 2000000~)와 겹치지 않는다.
EASY_TRAIN = range(3_000_000, 3_010_000)
EASY_EVAL = range(3_200_000, 3_200_200)
EASY_SCENARIO = "debug_chain"


# 공통 ---------------------------------------------------------------------------


def to_tensor(policy, batch: dict[str, np.ndarray]):
    obs = {k: np.asarray(batch[k], dtype=np.float32) for k in OBS_KEYS}
    return policy.obs_to_tensor(obs)[0]


def raw_logits(policy, obs_t):
    """마스크를 씌우기 전 후보 점수 (B, K)."""
    features = policy.extract_features(obs_t)
    latent_pi = policy.mlp_extractor.forward_actor(features)
    return policy.action_net(latent_pi)


def load_policy(path: Path, device: str = "cpu"):
    from sb3_contrib import MaskablePPO

    return MaskablePPO.load(str(path), device=device)


# 1. Greedy 판단 모으기 ------------------------------------------------------------------


def _collect_board(task: tuple) -> dict[str, Any]:
    scenario, seed, verdict, overrides = task
    env = AriadneEnv(scenario, overrides)
    env.world_factory = _factory(verdict)
    obs, info = env.reset(seed=seed)
    greedy = Greedy(env.cfg)
    rows: dict[str, list] = {k: [] for k in (*OBS_KEYS, "mask", "greedy", "greedy_nogoal")}
    done = False
    while not done:
        mask = np.asarray(info["action_mask"], dtype=bool)
        g = greedy.act(obs, info)
        nogoal = -1
        if mask[0] and mask[1:].any():
            other = dict(info)
            other["action_mask"] = mask.copy()
            other["action_mask"][0] = False
            nogoal = greedy.act(obs, other)
        elif not mask[0]:
            nogoal = g
        for k in OBS_KEYS:
            rows[k].append(np.asarray(obs[k], dtype=np.float16 if k in ("global", "local") else np.float32))
        rows["mask"].append(mask)
        rows["greedy"].append(g)
        rows["greedy_nogoal"].append(nogoal)
        obs, _, done, _, info = env.step(g)
    out = {k: np.stack(v) for k, v in rows.items()}
    out["scenario"] = scenario
    out["seed"] = seed
    out["outcome"] = env.world.outcome.name
    return out


def cmd_collect(per_scenario: int, workers: int) -> None:
    cfg = load_rl_config("ppo_main")
    train = seed_range(cfg, "train")
    rng = np.random.default_rng(SAMPLE_SEED)
    tasks = []
    for scenario in cfg["train_scenarios"]:
        verdicts = board_cache.load(scenario)
        pool = board_cache.usable_seeds(verdicts, train)
        for seed in sorted(rng.choice(pool, size=per_scenario, replace=False)):
            tasks.append((scenario, int(seed), verdicts[int(seed)], cfg["overrides"]))
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        boards = list(pool.map(_collect_board, tasks, chunksize=1))
    names = list(cfg["train_scenarios"])
    data = {k: np.concatenate([b[k] for b in boards]) for k in (*OBS_KEYS, "mask", "greedy", "greedy_nogoal")}
    data["board"] = np.concatenate([np.full(len(b["greedy"]), i) for i, b in enumerate(boards)])
    data["scenario"] = np.concatenate([np.full(len(b["greedy"]), names.index(b["scenario"])) for b in boards])
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "greedy_train.npz", **data)
    meta = {
        "boards": [[b["scenario"], b["seed"], b["outcome"]] for b in boards], "scenarios": names,
        "decisions": int(len(data["greedy"])), "sample_seed": SAMPLE_SEED,
        "note": "학습 판(1000000번대)에서 시나리오마다 무작위로 고른 판을 Greedy로 끝까지 둔 판단들. greedy_nogoal은 목표를 뺀 허용 후보 중 Greedy의 선택 (다른 후보가 없으면 -1)",
    }
    (OUT / "greedy_train.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    goal = float(np.mean(data["greedy"] == 0))
    print(f"판 {len(boards)}개, 판단 {meta['decisions']}개, Greedy가 목표를 고른 비율 {goal:.1%} ({time.perf_counter() - started:.0f}초)")


def load_data() -> dict[str, np.ndarray]:
    with np.load(OUT / "greedy_train.npz") as f:
        return {k: f[k] for k in f.files}


# 2. 로짓 크기와 분포 --------------------------------------------------------------------


def logit_stats(logits: np.ndarray, mask: np.ndarray) -> dict[str, np.ndarray]:
    """판단마다 허용 후보 위의 점수 통계."""
    stats: dict[str, list[float]] = {k: [] for k in ("std", "range", "top_gap", "p_max", "entropy_norm", "goal_minus_rest", "abs_mean")}
    for row, m in zip(logits, mask):
        z = row[m]
        stats["abs_mean"].append(float(np.abs(row).mean()))
        if z.size < 2:
            continue
        p = np.exp(z - z.max())
        p /= p.sum()
        top = np.sort(z)[::-1]
        stats["std"].append(float(z.std()))
        stats["range"].append(float(top[0] - top[-1]))
        stats["top_gap"].append(float(top[0] - top[1]))
        stats["p_max"].append(float(p.max()))
        stats["entropy_norm"].append(float(-(p * np.log(p + 1e-12)).sum() / math.log(z.size)))
        if m[0]:
            stats["goal_minus_rest"].append(float(row[0] - row[m][1:].mean()))
    return {k: np.array(v) for k, v in stats.items()}


def cmd_logits() -> None:
    import torch

    data = load_data()
    n = len(data["greedy"])
    rows, hist = [], {}
    for name, path in MODELS.items():
        model = load_policy(path)
        policy = model.policy
        policy.set_training_mode(False)
        out = []
        with torch.no_grad():
            for i in range(0, n, 256):
                batch = {k: data[k][i:i + 256] for k in OBS_KEYS}
                out.append(raw_logits(policy, to_tensor(policy, batch)).cpu().numpy())
        logits = np.concatenate(out)
        s = logit_stats(logits, data["mask"])
        hist[name] = s["std"]
        row = {"model": name, "decisions": n}
        for k, v in s.items():
            row[f"{k}_median"] = round(float(np.median(v)), 4)
            row[f"{k}_mean"] = round(float(np.mean(v)), 4)
        row["argmax_is_goal"] = round(float(np.mean(np.argmax(np.where(data["mask"], logits, -np.inf), axis=1) == 0)), 4)
        rows.append(row)
        print(f"{name}: 허용 후보 점수 표준편차 중앙값 {row['std_median']:.3f}, 범위 중앙값 {row['range_median']:.3f}, "
              f"최대 확률 평균 {row['p_max_mean']:.3f}, 정규화 엔트로피 평균 {row['entropy_norm_mean']:.3f}, "
              f"목표-나머지 평균 {row['goal_minus_rest_mean']:+.3f}, 결정적 선택이 목표 {row['argmax_is_goal']:.1%}", flush=True)
    write_rows(OUT / "logits.csv", rows)
    _plot_logits(hist, OUT / "fig_logits.png")


def _plot_logits(hist: dict[str, np.ndarray], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ariadne_nav.eval.step5_diag_report import BLUE, GRID, INK, INK2, MUTED, ORANGE, AQUA, SURFACE
    from ariadne_nav.viz.render import setup_font

    setup_font()
    fig, ax = plt.subplots(figsize=(8, 4), facecolor=SURFACE)
    bins = np.linspace(0, max(float(np.percentile(np.concatenate(list(hist.values())), 99)), 0.05), 50)
    for (name, v), color in zip(hist.items(), (MUTED, BLUE, ORANGE, AQUA)):
        ax.hist(v, bins=bins, histtype="step", linewidth=2, color=color, label=name, density=True)
    ax.set_title("판단마다 허용 후보 점수(로짓)의 표준편차", loc="left", fontsize=11, color=INK, fontweight="bold")
    ax.set_xlabel("표준편차 (0이면 모든 후보가 같은 점수 = 균등)", fontsize=9, color=INK2)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# 3. 층별 기울기 ------------------------------------------------------------------------

GROUPS = (
    ("features_extractor.global_map", "지도 CNN (전체 판)"),
    ("features_extractor.global_summary", "전체 판 요약"),
    ("features_extractor.local", "확대 창 CNN"),
    ("features_extractor.vector", "내 상태"),
    ("features_extractor.context", "상황 요약층"),
    ("features_extractor.candidate.0", "후보 특징층 1"),
    ("features_extractor.candidate.2", "후보 특징층 2"),
    ("action_net.score.0", "점수기 은닉층"),
    ("action_net.score.2", "점수기 마지막층"),
    ("mlp_extractor.value_net", "가치 은닉층"),
    ("value_net", "가치 출력층"),
)


def _group(name: str) -> str:
    for prefix, label in GROUPS:
        if name.startswith(prefix):
            return label
    return name


def _grad_norms(policy) -> dict[str, float]:
    sums: dict[str, float] = {}
    for name, p in policy.named_parameters():
        if p.grad is not None:
            sums[_group(name)] = sums.get(_group(name), 0.0) + float((p.grad.detach() ** 2).sum())
    return {k: math.sqrt(v) for k, v in sums.items()}


def _flat_grad(policy, prefix: str):
    import torch

    parts = [p.grad.detach().flatten() for n, p in policy.named_parameters() if n.startswith(prefix) and p.grad is not None]
    return torch.cat(parts) if parts else None


def cmd_grads(n_envs: int, seed: int) -> None:
    import torch
    import torch.nn.functional as F
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.vec_env import DummyVecEnv

    from ariadne_nav.rl.mixed_env import MixedScenarioEnv

    cfg = load_rl_config("ppo_main")
    train = seed_range(cfg, "train")
    verdicts = {s: board_cache.load(s) for s in cfg["train_scenarios"]}
    seeds = {s: board_cache.usable_seeds(verdicts[s], train) for s in cfg["train_scenarios"]}
    verdicts = {s: {k: v for k, v in verdicts[s].items() if k in train} for s in verdicts}
    rows = []
    for name, path in MODELS.items():
        started = time.perf_counter()
        vec = DummyVecEnv([lambda: MixedScenarioEnv(cfg["train_scenarios"], seeds, cfg.get("overrides"), verdicts) for _ in range(n_envs)])
        model = MaskablePPO.load(str(path), env=vec, device="cpu")
        model.set_random_seed(seed)
        _, callback = model._setup_learn(model.n_steps * n_envs, callback=None, reset_num_timesteps=True, progress_bar=False)
        callback.on_training_start(locals(), globals())
        model.collect_rollouts(model.env, callback, model.rollout_buffer, model.n_steps, use_masking=True)
        data = next(model.rollout_buffer.get(batch_size=None))
        policy = model.policy
        policy.set_training_mode(True)
        clip = float(model.clip_range(1.0))

        def losses(idx=None):
            obs = data.observations if idx is None else {k: v[idx] for k, v in data.observations.items()}
            take = (lambda t: t) if idx is None else (lambda t: t[idx])
            values, log_prob, entropy = policy.evaluate_actions(obs, take(data.actions).long().flatten(), action_masks=take(data.action_masks))
            adv = take(data.advantages)
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            ratio = torch.exp(log_prob - take(data.old_log_prob))
            pol = -torch.min(adv * ratio, adv * torch.clamp(ratio, 1 - clip, 1 + clip)).mean()
            val = F.mse_loss(take(data.returns), values.flatten())
            ent = -entropy.mean()
            return pol, val, ent

        pol, val, ent = losses()
        terms = {"정책": pol, f"엔트로피 ×{model.ent_coef}": model.ent_coef * ent, f"가치 ×{model.vf_coef}": model.vf_coef * val}
        norms = {}
        for term, loss in terms.items():
            policy.optimizer.zero_grad()
            loss.backward(retain_graph=True)
            norms[term] = _grad_norms(policy)
        policy.optimizer.zero_grad()
        (pol + model.ent_coef * ent + model.vf_coef * val).backward()
        total = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), float("inf")))
        # 기울기 방향이 묶음마다 같은가: 256개씩 4묶음의 정책 기울기 코사인 유사도
        perm = torch.randperm(len(data.advantages), generator=torch.Generator().manual_seed(seed))
        chunks = [perm[i::4] for i in range(4)]
        cos = {}
        for prefix, label in (("action_net", "점수기"), ("features_extractor.candidate", "후보 특징층"), ("features_extractor.context", "상황 요약층")):
            for kind in ("정책", "가치"):
                vecs = []
                for idx in chunks:
                    p_, v_, _ = losses(idx)
                    policy.optimizer.zero_grad()
                    (p_ if kind == "정책" else v_).backward()
                    vecs.append(_flat_grad(policy, prefix))
                if any(v is None for v in vecs):
                    continue  # 이 손실은 이 층에 기울기를 주지 않는다 (예: 가치 손실과 점수기)
                sims = [float(F.cosine_similarity(vecs[i], vecs[j], dim=0)) for i in range(4) for j in range(i + 1, 4)]
                cos[f"{label}·{kind}"] = round(float(np.mean(sims)), 3)
        policy.optimizer.zero_grad()
        param = {}
        for n_, p in policy.named_parameters():
            param[_group(n_)] = param.get(_group(n_), 0.0) + float((p.detach() ** 2).sum())
        adv_raw = data.advantages
        done_eps = int(np.asarray(model.rollout_buffer.episode_starts).sum())
        for label in [g for _, g in GROUPS]:
            rows.append({
                "model": name, "group": label, "param_norm": round(math.sqrt(param.get(label, 0.0)), 4),
                **{f"grad_{t}": round(norms[t].get(label, 0.0), 6) for t in terms},
            })
        rows.append({"model": name, "group": "전체", "param_norm": "", "grad_정책": "", "grad_total_before_clip": round(total, 4),
                     "clip_factor": round(min(1.0, model.max_grad_norm / max(total, 1e-12)), 4),
                     "policy_loss": round(float(pol), 5), "value_loss": round(float(val), 4), "entropy": round(float(-ent), 4),
                     "adv_raw_std": round(float(adv_raw.std()), 4), "returns_mean": round(float(data.returns.mean()), 4),
                     "cos": json.dumps(cos, ensure_ascii=False), "samples": len(adv_raw), "episodes_done": done_eps})
        print(f"{name}: 전체 기울기 {total:.3f} (잘림 배수 {min(1.0, model.max_grad_norm / max(total, 1e-12)):.3f}), "
              f"점수기 마지막층 기울기 정책 {norms['정책'].get('점수기 마지막층', 0):.4f} / 엔트로피 {list(norms.values())[1].get('점수기 마지막층', 0):.4f}, "
              f"상황 요약층 정책 {norms['정책'].get('상황 요약층', 0):.4f} / 가치 {list(norms.values())[2].get('상황 요약층', 0):.4f}, "
              f"코사인 {cos} ({time.perf_counter() - started:.0f}초)", flush=True)
        vec.close()
    write_rows(OUT / "grads.csv", rows)


# 4. 따라 배우기 -------------------------------------------------------------------------


def cmd_bc(epochs: int, batch: int, device: str) -> None:
    import torch
    import torch.nn.functional as F

    data = load_data()
    boards = np.unique(data["board"])
    rng = np.random.default_rng(SAMPLE_SEED)
    hold_boards = set(rng.choice(boards, size=max(1, len(boards) // 5), replace=False).tolist())
    hold = np.isin(data["board"], list(hold_boards))
    results = []
    for target in ("greedy", "greedy_nogoal"):
        y_all = data[target]
        mask_all = data["mask"].copy()
        if target == "greedy_nogoal":
            mask_all[:, 0] = False  # 목표를 뺀 후보 중에서 고른다
        keep = y_all >= 0
        tr = np.flatnonzero(keep & ~hold)
        te = np.flatnonzero(keep & hold)
        model = load_policy(MODELS["학습 전 (재현)"], device=device)  # 학습 전 모델과 같은 신경망·같은 초기값에서 시작
        policy = model.policy
        opt = torch.optim.Adam(policy.parameters(), lr=3e-4, eps=1e-5)

        def run(idx: np.ndarray, train: bool) -> tuple[float, float, float]:
            policy.set_training_mode(train)
            correct, total, loss_sum, p_sum = 0, 0, 0.0, 0.0
            order = rng.permutation(idx) if train else idx
            for i in range(0, len(order), batch):
                b = order[i:i + batch]
                obs = to_tensor(policy, {k: data[k][b] for k in OBS_KEYS})
                m = torch.as_tensor(mask_all[b], device=policy.device)
                y = torch.as_tensor(y_all[b], device=policy.device, dtype=torch.long)
                with torch.set_grad_enabled(train):
                    logits = raw_logits(policy, obs).masked_fill(~m, -1e8)
                    loss = F.cross_entropy(logits, y)
                    if train:
                        opt.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                        opt.step()
                prob = torch.softmax(logits.detach(), dim=1)
                correct += int((prob.argmax(1) == y).sum())
                p_sum += float(prob.gather(1, y[:, None]).sum())
                loss_sum += float(loss.detach()) * len(b)
                total += len(b)
            return correct / total, loss_sum / total, p_sum / total

        # 비교 기준: 목표 대상은 "허용되면 목표" 규칙, 목표를 뺀 대상은 허용 후보 중 무작위
        if target == "greedy":
            base = float(np.mean(np.where(mask_all[te, 0], 0, np.argmax(mask_all[te], axis=1)) == y_all[te]))
            base_name = "허용되면 늘 목표"
        else:
            base = float(np.mean(1.0 / mask_all[te].sum(axis=1)))
            base_name = "허용 후보 중 무작위 (기댓값)"
        acc0, loss0, p0 = run(te, False)
        print(f"[{target}] 학습 판단 {len(tr)}개, 확인 판단 {len(te)}개 (판 {len(hold_boards)}개). 기준 '{base_name}' {base:.1%}. "
              f"학습 전 확인 정확도 {acc0:.1%}, 정답 확률 {p0:.3f}", flush=True)
        steps = 0
        for epoch in range(1, epochs + 1):
            acc_tr, loss_tr, _ = run(tr, True)
            steps += math.ceil(len(tr) / batch)
            acc_te, loss_te, p_te = run(te, False)
            results.append({"target": target, "epoch": epoch, "grad_steps": steps, "train_acc": round(acc_tr, 4), "train_loss": round(loss_tr, 4),
                            "holdout_acc": round(acc_te, 4), "holdout_loss": round(loss_te, 4), "holdout_p_target": round(p_te, 4),
                            "baseline": round(base, 4), "baseline_name": base_name, "holdout_before": round(acc0, 4)})
            if epoch in (1, 2, 3, 5) or epoch % 5 == 0:
                print(f"  {epoch}에폭 ({steps}걸음): 학습 {acc_tr:.1%}, 확인 {acc_te:.1%}, 확인 정답 확률 {p_te:.3f}, 확인 손실 {loss_te:.3f}", flush=True)
    write_rows(OUT / "bc.csv", results)


# 5. 쉬운 판 -----------------------------------------------------------------------------


def easy_overrides() -> dict[str, Any]:
    """다단계 지뢰판에서 사전 지도를 정확하게 해 지뢰가 다 보이게 한다 (prior_prob 1, map_error_rate 0)."""
    hazards = copy.deepcopy(load_config(EASY_SCENARIO)["hazards"])
    for h in hazards:
        if "prior_map" in h:
            h["prior_map"].update(prior_prob=1.0, map_error_rate=0.0)
    return {"hazards": hazards, "obs": {"candidate_features": True}}


_EASY_AGENT: Any = None


def _easy_init(path: str | None, sampled: bool) -> None:
    global _EASY_AGENT
    if path is None:
        _EASY_AGENT = None
        return
    from ariadne_nav.eval.step5_diag import SampledPPO
    from ariadne_nav.rl.agent import PPOAgent

    agent = PPOAgent(path)
    _EASY_AGENT = SampledPPO(agent) if sampled else agent


def _easy_episode(task: tuple) -> dict[str, Any]:
    from ariadne_nav.eval.runner import play

    method, seed = task
    agent = None
    if method.startswith("ppo"):
        agent = _EASY_AGENT
        if hasattr(agent, "begin"):
            agent.begin(seed)
    episode, _, _ = play(EASY_SCENARIO, "ppo" if agent else method, seed, easy_overrides(), agent=agent)
    return {"method": method, "scenario": EASY_SCENARIO, "seed": seed, "outcome": episode.outcome.name,
            "ticks": episode.ticks, "decisions": episode.decisions, "killer": episode.killer or ""}


def _easy_eval(method: str, path: Path | None, sampled: bool, workers: int) -> list[dict[str, Any]]:
    with ProcessPoolExecutor(max_workers=workers, initializer=_easy_init, initargs=(str(path) if path else None, sampled)) as pool:
        return list(pool.map(_easy_episode, [(method, s) for s in EASY_EVAL], chunksize=4))


def cmd_easy(steps: int, n_envs: int, workers: int) -> None:
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

    from ariadne_nav.rl.mixed_env import MixedScenarioEnv
    from ariadne_nav.rl.policy import CandidatePolicy
    from ariadne_nav.rl.train import EpisodeLog

    cfg = load_rl_config("ppo_main")  # 본 실험과 같은 PPO·신경망 설정
    out = OUT / "easy_debug_chain"
    out.mkdir(parents=True, exist_ok=True)
    overrides = easy_overrides()
    if not (out / "final.zip").exists():
        seeds = {EASY_SCENARIO: list(EASY_TRAIN)}
        vec = VecMonitor(DummyVecEnv([lambda: MixedScenarioEnv([EASY_SCENARIO], seeds, overrides, None) for _ in range(n_envs)]))
        model = MaskablePPO(CandidatePolicy, vec, policy_kwargs={"network": cfg["network"]}, seed=0, device="auto", verbose=0, **cfg["ppo"])
        model.save(str(out / "untrained.zip"))
        model.set_logger(configure(str(out), ["csv"]))
        log = EpisodeLog(out / "episodes.csv", [EASY_SCENARIO])
        started = time.perf_counter()
        model.learn(steps, callback=CallbackList([CheckpointCallback(max(50_000 // n_envs, 1), str(out / "checkpoints"), name_prefix="ppo"), log]))
        model.save(str(out / "final.zip"))
        vec.close()
        info = {"scenario": EASY_SCENARIO, "overrides": "사전 지도 정확 (prior_prob 1, map_error_rate 0)", "steps": int(model.num_timesteps),
                "n_envs": n_envs, "seconds": round(time.perf_counter() - started, 1), "device": str(model.device),
                "train_seeds": [EASY_TRAIN.start, EASY_TRAIN.stop - 1], "eval_seeds": [EASY_EVAL.start, EASY_EVAL.stop - 1],
                "ppo": cfg["ppo"], "network": cfg["network"],
                "note": "본 실험과 같은 PPO·신경망 설정. 판 수만 다르다 (n_envs). 본 실험 저장본·결과와 따로 둔다."}
        (out / "run.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"학습 끝: {info['steps']} 판단, {info['seconds'] / 60:.1f}분", flush=True)

    path = out / "eval.csv"
    have = {r["method"] for r in csv.DictReader(path.open(encoding="utf-8"))} if path.exists() else set()
    jobs: list[tuple[str, Path | None, bool]] = [("random", None, False), ("greedy", None, False), ("center", None, False),
                                                  ("ppo_untrained_det", out / "untrained.zip", False), ("ppo_untrained_sample", out / "untrained.zip", True)]
    for ckpt in sorted((out / "checkpoints").glob("ppo_*_steps.zip"), key=lambda p: int(p.stem.split("_")[1])):
        jobs.append((f"ppo@{ckpt.stem}_det", ckpt, False))
    jobs += [("ppo@final_det", out / "final.zip", False), ("ppo@final_sample", out / "final.zip", True)]
    for method, model_path, sampled in jobs:
        if method in have:
            continue
        rows = _easy_eval(method, model_path, sampled, workers)
        write_rows(path, rows, append=True)
        print(f"{method}: 성공 {np.mean([r['outcome'] == 'SUCCESS' for r in rows]):.1%}", flush=True)
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    succ = lambda m: {(r["scenario"], int(r["seed"])): r["outcome"] == "SUCCESS" for r in rows if r["method"] == m}  # noqa: E731
    for a, b in (("ppo@final_det", "random"), ("ppo@final_det", "center"), ("ppo@final_det", "ppo_untrained_det"), ("ppo@final_sample", "ppo_untrained_sample")):
        p = pair(succ(a), succ(b))
        low, high = p.interval
        print(f"{a} vs {b}: {p.wins}:{p.losses}, 차이 {p.difference:+.1%} ({low:+.1%}~{high:+.1%}), p={p.p_value:.3g}")


# 6. 경로 위험 특징 (2번 준비) ------------------------------------------------------------


def _pathrisk_board(task: tuple) -> list[dict[str, Any]]:
    """학습 판을 Random으로 끝까지 두며 판단마다 후보의 경로 위험 합·최대를 남긴다 (학습 초기 정책이 거의 균등해서)."""
    from ariadne_nav.agents.random_agent import RandomAgent

    scenario, seed, verdict, overrides = task
    env = AriadneEnv(scenario, overrides)
    env.world_factory = _factory(verdict)
    obs, info = env.reset(seed=seed)
    agent = RandomAgent(np.random.default_rng(seed))
    rows = []
    done = False
    while not done:
        sums, maxs = env.candidate_path_risk_raw(info["view"])
        valid = np.asarray(info["candidate_valid"], dtype=bool)
        mask = np.asarray(info["action_mask"], dtype=bool)
        for j in np.flatnonzero(valid):
            rows.append({"scenario": scenario, "seed": seed, "t": env.world.t, "slot": int(j), "goal": j == 0,
                         "allowed": bool(mask[j]), "sum": float(sums[j]), "max": float(maxs[j])})
        obs, _, done, _, info = env.step(agent.act(obs, info))
    return rows


def _pathrisk_replay(task: tuple) -> list[dict[str, Any]]:
    """지난 진단의 실패한 판을 같은 저장본(결정적)으로 다시 두고, 회피 가능 판단에서 후보마다 경로 위험을 잰다."""
    scenario, seed, verdict, overrides, wanted = task
    env = AriadneEnv(scenario, overrides)
    env.world_factory = _factory(verdict)
    obs, info = env.reset(seed=seed)
    out = []
    index = 0
    done = False
    while not done and index <= max(wanted):
        if index in wanted:
            sums, maxs = env.candidate_path_risk_raw(info["view"])
            risk = info["view"].risk_map()
            cells = info["candidates"]
            out.append({"scenario": scenario, "seed": seed, "index": index, "t": env.world.t,
                        "sums": [float(x) for x in sums], "maxs": [float(x) for x in maxs],
                        "cell": [float(risk[int(c[0]), int(c[1])]) for c in cells]})
        action = _EASY_AGENT.act(obs, info)
        obs, _, done, _, info = env.step(action)
        index += 1
    return out


def _auc(alive: list[float], dead: list[float]) -> float | None:
    """살 후보가 못 사는 후보보다 값이 작을 확률 (같으면 반). 같은 판단 안의 쌍만 센다."""
    if not alive or not dead:
        return None
    a = np.asarray(alive)[:, None]
    d = np.asarray(dead)[None, :]
    return float(((a < d) + 0.5 * (a == d)).mean())


def cmd_pathrisk(per_scenario: int, workers: int) -> None:
    cfg = load_rl_config("ppo_main")
    overrides = cfg["overrides"]  # 저장본이 본 관측 그대로 (경로 위험은 따로 계산)
    train = seed_range(cfg, "train")
    rng = np.random.default_rng(SAMPLE_SEED + 1)
    tasks = []
    for scenario in cfg["train_scenarios"]:
        verdicts = board_cache.load(scenario)
        pool = board_cache.usable_seeds(verdicts, train)
        for seed in sorted(rng.choice(pool, size=per_scenario, replace=False)):
            tasks.append((scenario, int(seed), verdicts[int(seed)], overrides))
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [r for board in pool.map(_pathrisk_board, tasks, chunksize=1) for r in board]
    write_rows(OUT / "pathrisk_train.csv", rows)
    print(f"학습 판 {len(tasks)}개 (Random), 후보 {len(rows)}개 ({time.perf_counter() - started:.0f}초)", flush=True)

    # 지난 진단의 회피 가능 판단 108개
    diag = ROOT / "outputs" / "step5_diag" / "ppo_main_seed0"
    decisions = list(csv.DictReader((diag / "failure_decisions.csv").open(encoding="utf-8")))
    avoid = [r for r in decisions if r["chosen_survives"] == "False" and int(r["alternatives_survive"]) > 0]
    best = json.loads((diag / "best.json").read_text(encoding="utf-8"))
    by_board: dict[tuple[str, int], set[int]] = {}
    for r in avoid:
        by_board.setdefault((r["scenario"], int(r["seed"])), set()).add(int(r["index"]))
    verdicts = {s: board_cache.load(s) for s in cfg["train_scenarios"]}
    jobs = [(s, seed, verdicts[s][seed], overrides, idx) for (s, seed), idx in by_board.items()]
    with ProcessPoolExecutor(max_workers=workers, initializer=_easy_init, initargs=(best["path"], False)) as pool:
        got = {(g["scenario"], g["seed"], g["index"]): g for board in pool.map(_pathrisk_replay, jobs, chunksize=1) for g in board}
    out = []
    mismatch = 0
    for r in avoid:
        g = got[(r["scenario"], int(r["seed"]), int(r["index"]))]
        cand = json.loads(r["candidates"])
        action = int(r["action"])
        alive = [c for c in cand if c["survives"]]
        dead = [c for c in cand if not c["survives"]]
        for c in cand:  # 지난번 기록(plan_path로 잰 경로 최대 위험)과 같은지
            if not np.isclose(g["maxs"][c["slot"]], c["path_risk_max"], atol=1e-4) and not (c["path_risk_max"] == 0 and g["maxs"][c["slot"]] == 0):
                mismatch += 1
        row = {"scenario": r["scenario"], "seed": r["seed"], "index": r["index"], "alive": len(alive), "dead": len(dead)}
        for name, values in (("cell", g["cell"]), ("max", g["maxs"]), ("sum", g["sums"])):
            best_alt = min(values[c["slot"]] for c in alive if c["slot"] != action)
            chosen = values[action]
            row[f"{name}_vs_chosen"] = ("살 후보가 더 낮음" if best_alt < chosen - 1e-9 else
                                       "같음" if best_alt <= chosen + 1e-9 else "고른 후보가 더 낮음")
            row[f"{name}_auc"] = _auc([values[c["slot"]] for c in alive], [values[c["slot"]] for c in dead])
        out.append(row)
    write_rows(OUT / "pathrisk_avoidable.csv", out)
    print(f"회피 가능 판단 {len(out)}개, 지난 기록과 경로 최대 위험이 다른 후보 {mismatch}개", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("collect", "logits", "grads", "bc", "easy", "pathrisk"))
    parser.add_argument("--per-scenario", type=int, default=60)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=300_000)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.command == "collect":
        cmd_collect(args.per_scenario, args.workers)
    elif args.command == "logits":
        cmd_logits()
    elif args.command == "grads":
        cmd_grads(args.envs, args.seed)
    elif args.command == "bc":
        cmd_bc(args.epochs, args.batch, args.device)
    elif args.command == "pathrisk":
        cmd_pathrisk(args.per_scenario, args.workers)
    else:
        cmd_easy(args.steps, args.envs, args.workers)


if __name__ == "__main__":
    main()
