"""갱신마다 기울기와 파라미터 변화를 기록하는 MaskablePPO (11/11 추출기 분리 짧은 비교 실험).

`ProbedMaskablePPO.train`은 sb3-contrib 2.9.2 `MaskablePPO.train`과 같은 계산이다. 다른 점은 하나다.
`loss.backward()` 대신 손실 세 항(정책, ent_coef × 엔트로피, vf_coef × 가치)의 기울기를 따로 구해 더한다.
더하는 순서만 달라서 갱신은 부동소수 오차 안에서 같다 (tests/test_rl_probe.py가 확인한다).
clip_range_vf와 target_kl은 지금 설정에서 쓰지 않으므로 받지 않는다.

기록 (실행 폴더):
  probe_steps.csv     최적화 한 번(미니배치 하나)마다 한 줄
  probe_rollouts.csv  rollout 한 번(train 한 번, 최적화 32번)마다 한 줄

정책 쪽 파라미터: 정책이 쓰는 추출기(`features_extractor`)와 점수기(`action_net`). 공유형(A)에서는 이 추출기를
가치도 같이 쓴다. 가치 쪽 파라미터: 분리형의 가치 추출기(`vf_features_extractor`), 가치 은닉층, 가치 출력층.
"""

from __future__ import annotations

import csv
import math
import time
from functools import reduce
from pathlib import Path
from typing import Any

import numpy as np
import torch as th
from gymnasium import spaces
from sb3_contrib import MaskablePPO
from stable_baselines3.common.save_util import load_from_zip_file
from stable_baselines3.common.utils import explained_variance
from torch.nn import functional as F

ADAM_EPS_DEFAULT = 1e-5

# (이름 앞부분, 묶음 이름). 앞에서부터 맞춰 본다.
GROUPS = (
    ("features_extractor.global_map", "pi.global_map"),
    ("features_extractor.global_summary", "pi.global_summary"),
    ("features_extractor.local", "pi.local"),
    ("features_extractor.vector", "pi.vector"),
    ("features_extractor.context", "pi.context"),
    ("features_extractor.candidate", "pi.candidate"),
    ("mlp_extractor.policy_net", "pi.mlp"),
    ("action_net.score.0", "head.hidden"),
    ("action_net.score.2", "head.last"),
    ("action_net.delegate", "head.delegate"),  # 맡기기 점수 (11/29). 없는 모델은 0으로 적힌다
    ("vf_features_extractor", "vf.extractor"),
    ("mlp_extractor.value_net", "vf.hidden"),
    ("value_net", "vf.out"),
)
GROUP_NAMES = tuple(dict.fromkeys(label for _, label in GROUPS))
POLICY_GROUPS = tuple(g for g in GROUP_NAMES if g.startswith(("pi.", "head.")))


def group_of(name: str) -> str:
    for prefix, label in GROUPS:
        if name == prefix or name.startswith(prefix + "."):
            return label
    raise ValueError(f"묶음을 모르는 파라미터: {name}")


def is_policy_side(name: str) -> bool:
    return group_of(name) in POLICY_GROUPS


# 입력이 늘었을 때 새 열을 0으로 채워도 되는 가중치. 새 입력은 뒤에 붙으므로 새 열도 뒤에 있다.
# - 후보 요약의 첫 층 (입력 = [특징 지도 64 | cand], 11/24 최근 이동 기록)
# - 내 상태 요약의 첫 층 (입력 = [vector | self], 11/26 체력 변화가 self 맨 뒤에 붙음)
PADDABLE = ("features_extractor.candidate.0.weight", "features_extractor.vector.0.weight")
# 원본에 없어도 되는 새 출력층 (맡기기 점수, 11/29). 0으로 시작해야 한다
NEW_HEAD_PREFIX = "action_net.delegate."
NEW_ZERO_PREFIXES = (NEW_HEAD_PREFIX, "memory_pi.", "memory_vf.")
NEW_MEMORY_PREFIXES = ("lstm_actor.", "lstm_critic.")


def copy_initial(policy, source: str | Path, pad_new_inputs: bool = False) -> dict[str, Any]:
    """저장된 공유형 모델(source)의 가중치를 policy에 복사한다.

    정책 쪽(추출기 → 정책 추출기, 점수기)과 가치 쪽(추출기 → 가치 추출기, 가치 은닉층·출력층)을 모두 복사한다.
    그래서 분리형도 학습 전의 행동 확률과 가치가 공유형과 같다. 다른 것은 기울기가 흐르는 길뿐이다.

    pad_new_inputs: 입력이 늘어난 관측(11/24 후보 특징의 최근 이동 기록, 11/26 self의 체력 변화)이면 그 입력을 받는
    첫 층(PADDABLE)의 원래 열을 복사하고 새 열은 0으로 둔다. 그래서 새 입력 값과 상관없이 학습 전 출력이 원본과 같다.
    그 밖의 모양 차이는 에러다.
    """
    _, params, _ = load_from_zip_file(str(source), device="cpu")
    src = params["policy"]
    if any(k.startswith("vf_features_extractor.") and not th.equal(v, src["features_extractor." + k.split(".", 1)[1]])
           for k, v in src.items()):
        raise ValueError("가치 추출기가 정책 추출기와 다른 저장본입니다. 공유형 학습 전 모델을 주세요")
    target = policy.state_dict()
    same_before = True
    new = {}
    padded: list[dict[str, Any]] = []
    for name, value in target.items():
        key = name
        for prefix in ("pi_features_extractor.", "vf_features_extractor."):
            if name.startswith(prefix):
                key = "features_extractor." + name[len(prefix):]
        if key not in src:
            # LSTM 정책 L (11/29)의 LSTM은 원본에 없다. 만든 값을 그대로 둔다. 출력은 0으로 시작하는 memory_*를 거쳐서
            # 학습 전 출력에 영향이 없다 (아래에서 0인지 확인한다)
            if pad_new_inputs and key.startswith(NEW_MEMORY_PREFIXES):
                padded.append({"name": name, "from": None, "to": list(value.shape)})
                same_before = False
                new[name] = value.detach().cpu().clone()
                continue
            # 맡기기 점수층 (11/29), LSTM 출력층은 원본에 없다. 0으로 만든 값을 그대로 둔다
            if pad_new_inputs and key.startswith(NEW_ZERO_PREFIXES) and not th.any(value):
                padded.append({"name": name, "from": None, "to": list(value.shape)})
                same_before = False
                new[name] = value.detach().cpu().clone()
                continue
            raise KeyError(f"원본에 없는 가중치: {key}")
        old = src[key]
        if old.shape != value.shape:
            grows = (
                pad_new_inputs and key in PADDABLE and value.dim() == 2 and old.dim() == 2
                and value.shape[0] == old.shape[0] and value.shape[1] > old.shape[1]
            )
            if not grows:
                raise ValueError(f"모양이 다릅니다: {name} {tuple(value.shape)} / {key} {tuple(old.shape)}")
            wide = th.zeros(value.shape, dtype=old.dtype)
            wide[:, : old.shape[1]] = old
            padded.append({"name": name, "from": list(old.shape), "to": list(value.shape)})
            same_before = False
            new[name] = wide
            continue
        same_before = same_before and th.equal(value.detach().cpu(), old)
        new[name] = old
    policy.load_state_dict(new, strict=True)
    return {"source": str(source), "tensors": len(new), "already_equal": bool(same_before), "padded": padded}


class ProbedMaskablePPO(MaskablePPO):
    """MaskablePPO와 같게 배우고, 갱신마다 기울기·자르기·eps·파라미터 변화를 기록한다."""

    probe_dir: Path | None = None

    def _excluded_save_params(self) -> list[str]:
        return [*super()._excluded_save_params(), "probe_dir", "_probe_rollout"]

    # 기록 ---------------------------------------------------------------------------

    def _write(self, name: str, rows: list[dict[str, Any]]) -> None:
        if self.probe_dir is None or not rows:
            return
        path = Path(self.probe_dir) / name
        new = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            if new:
                writer.writeheader()
            writer.writerows(rows)

    # 학습 ---------------------------------------------------------------------------

    def train(self) -> None:
        if self.clip_range_vf is not None or self.target_kl is not None:
            raise NotImplementedError("clip_range_vf·target_kl은 기록 학습기에서 받지 않습니다 (지금 설정은 둘 다 없음)")
        if not isinstance(self.action_space, spaces.Discrete):
            raise NotImplementedError("Discrete 행동만 받습니다")
        policy = self.policy
        policy.set_training_mode(True)
        self._update_learning_rate(policy.optimizer)
        clip_range = self.clip_range(self._current_progress_remaining)  # type: ignore[operator]

        named = [(n, p) for n, p in policy.named_parameters() if p.requires_grad]
        params = [p for _, p in named]
        groups = [group_of(n) for n, _ in named]
        pi_side = [is_policy_side(n) for n, _ in named]
        group_index = {g: [i for i, x in enumerate(groups) if x == g] for g in GROUP_NAMES}
        pi_idx = [i for i, s in enumerate(pi_side) if s]
        head_idx = [i for i, (n, _) in enumerate(named) if n.startswith("action_net.")]
        ext_idx = [i for i in pi_idx if i not in head_idx]
        opt = policy.optimizer
        eps = float(opt.param_groups[0].get("eps", ADAM_EPS_DEFAULT))
        beta2 = float(opt.param_groups[0].get("betas", (0.9, 0.999))[1])
        start = [p.detach().clone() for p in params]
        start_norm = self._group_values([float(th.sum(p.detach() ** 2)) for p in params], group_index, sqrt=True)
        started = time.perf_counter()
        rollout = int(getattr(self, "_probe_rollout", 0))
        self._probe_rollout = rollout + 1

        entropy_losses, pg_losses, value_losses, clip_fractions = [], [], [], []
        step_rows: list[dict[str, Any]] = []
        approx_kl_divs: list[float] = []
        for epoch in range(self.n_epochs):
            approx_kl_divs = []
            for batch_no, rollout_data in enumerate(self.rollout_buffer.get(self.batch_size)):
                actions = rollout_data.actions.long().flatten()
                values, log_prob, entropy = policy.evaluate_actions(
                    rollout_data.observations, actions, action_masks=rollout_data.action_masks
                )
                values = values.flatten()
                advantages = rollout_data.advantages
                if self.normalize_advantage:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
                ratio = th.exp(log_prob - rollout_data.old_log_prob)
                policy_loss_1 = advantages * ratio
                policy_loss_2 = advantages * th.clamp(ratio, 1 - clip_range, 1 + clip_range)
                policy_loss = -th.min(policy_loss_1, policy_loss_2).mean()
                pg_losses.append(policy_loss.item())
                clip_fraction = th.mean((th.abs(ratio - 1) > clip_range).float()).item()
                clip_fractions.append(clip_fraction)
                value_loss = F.mse_loss(rollout_data.returns, values)
                value_losses.append(value_loss.item())
                entropy_loss = -th.mean(-log_prob) if entropy is None else -th.mean(entropy)
                entropy_losses.append(entropy_loss.item())
                with th.no_grad():
                    log_ratio = log_prob - rollout_data.old_log_prob
                    approx_kl_div = float(th.mean((th.exp(log_ratio) - 1) - log_ratio).cpu().numpy())
                    approx_kl_divs.append(approx_kl_div)

                # 세 항의 기울기를 따로 구한다. 합은 loss.backward()와 같다.
                terms = (policy_loss, self.ent_coef * entropy_loss, self.vf_coef * value_loss)
                g_pol, g_ent, g_val = (
                    th.autograd.grad(term, params, retain_graph=i < 2, allow_unused=True) for i, term in enumerate(terms)
                )
                opt.zero_grad(set_to_none=True)
                for j, p in enumerate(params):
                    parts = [g[j] for g in (g_pol, g_ent, g_val) if g[j] is not None]
                    # 항이 하나뿐이면 복사한다. 그대로 넣으면 아래 자르기가 기록용 기울기까지 바꾼다.
                    p.grad = (reduce(th.add, parts) if len(parts) > 1 else parts[0].clone()) if parts else None
                total = float(th.nn.utils.clip_grad_norm_(params, self.max_grad_norm))
                # torch와 같은 계수: max_norm / (전체 + 1e-6), 1에서 자른다
                coef = min(1.0, self.max_grad_norm / (total + 1e-6))
                before = [p.detach().clone() for p in params]
                opt.step()

                with th.no_grad():
                    row = self._step_row(
                        params, g_pol, g_ent, g_val, before, group_index, pi_idx, head_idx, ext_idx, total, coef, eps, beta2
                    )
                row.update(
                    rollout=rollout, timesteps=int(self.num_timesteps), epoch=epoch, batch=batch_no, samples=len(actions),
                    entropy=-entropy_losses[-1], approx_kl=approx_kl_div, clip_fraction=clip_fraction,
                    policy_loss=pg_losses[-1], value_loss=value_losses[-1],
                )
                step_rows.append(row)
            self._n_updates += 1
        explained_var = explained_variance(self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten())

        with th.no_grad():
            moved = self._group_values([float(th.sum((p.detach() - s) ** 2)) for p, s in zip(params, start)], group_index, sqrt=True)
        order = ["rollout", "timesteps", "epoch", "batch", "samples"]
        step_rows = [{**{k: r[k] for k in order}, **{k: v for k, v in r.items() if k not in order}} for r in step_rows]
        for r in step_rows:
            r["explained_variance"] = float(explained_var)
        self._write("probe_steps.csv", step_rows)
        coefs = np.array([r["clip_coef"] for r in step_rows])
        summary = {
            "rollout": rollout, "timesteps": int(self.num_timesteps), "updates": len(step_rows),
            "entropy": float(np.mean([-x for x in entropy_losses])), "approx_kl_last_epoch": float(np.mean(approx_kl_divs)),
            "clip_fraction": float(np.mean(clip_fractions)), "explained_variance": float(explained_var),
            "value_loss": float(np.mean(value_losses)), "policy_loss": float(np.mean(pg_losses)),
            "clip_coef_median": float(np.median(coefs)), "clipped_share": float(np.mean(coefs < 1.0)),
            **{f"norm_{g}": start_norm[g] for g in GROUP_NAMES},
            **{f"moved_{g}": moved[g] for g in GROUP_NAMES},
            "train_seconds": round(time.perf_counter() - started, 2),
        }
        self._write("probe_rollouts.csv", [summary])

        self.logger.record("train/entropy_loss", np.mean(entropy_losses))
        self.logger.record("train/policy_gradient_loss", np.mean(pg_losses))
        self.logger.record("train/value_loss", np.mean(value_losses))
        self.logger.record("train/approx_kl", np.mean(approx_kl_divs))
        self.logger.record("train/clip_fraction", np.mean(clip_fractions))
        self.logger.record("train/explained_variance", explained_var)
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/clip_range", clip_range)
        self.logger.record("probe/clip_coef_median", float(np.median(coefs)))
        self.logger.record("probe/frac_below_eps_pi", float(np.median([r["frac_below_eps_pi"] for r in step_rows])))

    @staticmethod
    def _group_values(values: list[float], group_index: dict[str, list[int]], sqrt: bool) -> dict[str, float]:
        out = {}
        for g, idx in group_index.items():
            s = sum(values[i] for i in idx)
            out[g] = math.sqrt(s) if sqrt else s
        return out

    def _step_row(self, params, g_pol, g_ent, g_val, before, group_index, pi_idx, head_idx, ext_idx,
                  total: float, coef: float, eps: float, beta2: float) -> dict[str, Any]:
        n = len(params)
        zero = th.zeros((), device=params[0].device)

        def sq(gs, idx):
            return th.stack([(gs[i].double() ** 2).sum() if gs[i] is not None else zero.double() for i in idx]).sum()

        def pi_signal(i):
            parts = [g[i] for g in (g_pol, g_ent) if g[i] is not None]
            return reduce(th.add, parts) if parts else None

        signal = [pi_signal(i) for i in range(n)]
        every = list(range(n))
        sums = th.stack([
            sq(g_pol, every), sq(g_ent, every), sq(g_val, every),
            sq(signal, pi_idx), sq(g_val, pi_idx),
        ]).cpu().numpy()
        row: dict[str, Any] = {
            "g_pol": math.sqrt(sums[0]), "g_ent": math.sqrt(sums[1]), "g_val": math.sqrt(sums[2]),
            "g_total": total, "clip_coef": coef, "clip_ratio": self.max_grad_norm / max(total, 1e-12),
            "g_pi_side": math.sqrt(sums[3]), "g_val_on_pi_side": math.sqrt(sums[4]),
        }
        row["g_pi_side_clipped"] = row["g_pi_side"] * coef

        # 자른 뒤 정책 기울기(정책 + 엔트로피 항, 정책 쪽 파라미터)가 Adam eps보다 작은 원소 비율.
        # 자르지 않았다면(계수 1)의 비율도 같이 남겨 자르기의 몫을 가른다.
        def below(idx, scale):
            hit = th.zeros((), device=params[0].device, dtype=th.float64)
            count = 0
            for i in idx:
                count += params[i].numel()
                if signal[i] is None:
                    hit = hit + params[i].numel()
                else:
                    hit = hit + (signal[i].abs() * scale < eps).sum()
            return hit, count

        fr = []
        for idx, scale in ((pi_idx, coef), (head_idx, coef), (ext_idx, coef), (pi_idx, 1.0)):
            hit, count = below(idx, scale)
            fr.append((hit, count))
        hits = th.stack([h.double() if th.is_tensor(h) else th.tensor(float(h), dtype=th.float64) for h, _ in fr]).cpu().numpy()
        row["frac_below_eps_pi"] = float(hits[0] / max(fr[0][1], 1))
        row["frac_below_eps_head"] = float(hits[1] / max(fr[1][1], 1))
        row["frac_below_eps_pi_extractor"] = float(hits[2] / max(fr[2][1], 1))
        row["frac_below_eps_pi_unclipped"] = float(hits[3] / max(fr[3][1], 1))

        # Adam이 실제로 나누는 값 sqrt(v_hat)이 eps보다 작은 원소 비율 (정책 쪽)
        state = self.policy.optimizer.state
        v_hit = th.zeros((), device=params[0].device, dtype=th.float64)
        v_count = 0
        for i in pi_idx:
            st = state.get(params[i])
            if not st or "exp_avg_sq" not in st:
                continue
            step = float(st["step"])
            v_hat = st["exp_avg_sq"] / (1.0 - beta2 ** step)
            v_hit = v_hit + (v_hat.sqrt() < eps).sum()
            v_count += params[i].numel()
        row["frac_adam_v_below_eps_pi"] = float(v_hit.cpu()) / max(v_count, 1)

        # 실제 파라미터 변화량 (최적화기 적용 후 - 전), 묶음별
        moved = th.stack([((p.detach() - b).double() ** 2).sum() for p, b in zip(params, before)]).cpu().numpy()
        for g, idx in group_index.items():
            row[f"dtheta_{g}"] = math.sqrt(sum(moved[i] for i in idx))
        row["dtheta_pi_side"] = math.sqrt(sum(moved[i] for i in pi_idx))
        row["dtheta_value_side"] = math.sqrt(sum(moved[i] for i in range(n) if i not in set(pi_idx)))
        # 정책 쪽 묶음별 정책 기울기 크기 (자르기 전)
        per = th.stack([(signal[i].double() ** 2).sum() if signal[i] is not None else zero.double() for i in range(n)]).cpu().numpy()
        for g in POLICY_GROUPS:
            row[f"gpi_{g}"] = math.sqrt(sum(per[i] for i in group_index[g]))
        return row
