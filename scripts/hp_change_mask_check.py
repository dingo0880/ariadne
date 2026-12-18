"""H가 체력 변화 입력을 쓰는지 (11/27, 사용자가 먼저 계산한 결과를 다시 확인). 방사능 검증 판, 재학습 없음.

H(시드 0·1·2 final.zip, 결정적)로 방사능 검증 판 100판을 돈다. 관측의 체력 변화(self 맨 뒤)가 0보다 작은 판단마다
그 값만 0으로 가렸을 때 결정적 행동이 바뀌는지와 행동 확률의 총변동거리를 잰다. 실제 진행은 원래 입력으로 한다.
끝·틱은 H 평가 기록(outputs/step5_hp_change/episodes.csv)과 같아야 한다.

  python scripts/hp_change_mask_check.py
결과: outputs/step5_hp_change/mask_check.csv, mask_check.txt
"""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from ariadne_nav.eval.runner import play
from ariadne_nav.eval.step5_diag import _factory, boards, read_rows, write_rows
from ariadne_nav.rl.settings import load_rl_config

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "step5_hp_change"
CONFIG = "ppo_split_hpchange"
_AGENTS: dict[int, Any] = {}


class MaskProbe:
    def __init__(self, agent):
        self.agent = agent
        self.model = agent.model
        self.n = 0
        self.changed = 0
        self.tv_max = 0.0

    def _probs(self, obs, mask):
        import torch

        with torch.no_grad():
            obs_t, _ = self.model.policy.obs_to_tensor(obs)
            return self.model.policy.get_distribution(obs_t, action_masks=mask[None]).distribution.probs[0].cpu().numpy()

    def act(self, obs, info):
        a = int(self.agent.act(obs, info))
        if float(obs["self"][-1]) < 0.0:
            mask = np.asarray(info["action_mask"], dtype=bool)
            hidden = dict(obs, self=obs["self"].copy())
            hidden["self"][-1] = 0.0
            b, _ = self.model.predict(hidden, action_masks=mask, deterministic=True)
            p, q = self._probs(obs, mask), self._probs(hidden, mask)
            self.n += 1
            self.changed += int(int(b) != a)
            self.tv_max = max(self.tv_max, float(0.5 * np.abs(p - q).sum()))
        return a


def run(task: tuple) -> dict[str, Any]:
    seed, board, verdict, overrides = task
    if seed not in _AGENTS:
        from ariadne_nav.rl.agent import PPOAgent

        _AGENTS[seed] = PPOAgent(ROOT / "outputs" / "rl" / f"split_H_hpchange_seed{seed}" / "final.zip")
    probe = MaskProbe(_AGENTS[seed])
    ep, _, _ = play("radiation", "ppo", board, overrides, agent=probe, world_factory=_factory(verdict))
    return {"seed": seed, "board": board, "outcome": ep.outcome.name, "ticks": ep.ticks,
            "drop_decisions": probe.n, "changed": probe.changed, "tv_max": probe.tv_max}


def main() -> None:
    cfg = load_rl_config(CONFIG)
    base = [(seed, v) for s, seed, v in boards(cfg, role="validation") if s == "radiation"]
    old = {(int(r["method"].split("_s")[1][0]), int(r["seed"])): (r["outcome"], int(r["ticks"]))
           for r in read_rows(OUT / "episodes.csv") if r["scenario"] == "radiation"}
    tasks = [(s, b, v, cfg["overrides"]) for s in (0, 1, 2) for b, v in base]
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=15) as pool:
        rows = list(pool.map(run, tasks, chunksize=1))
    for r in rows:
        r["reproduced"] = (r["outcome"], r["ticks"]) == old[(r["seed"], r["board"])]
    write_rows(OUT / "mask_check.csv", rows)
    lines = [f"H 방사능 검증 판 {len(rows)}판, {(time.perf_counter() - started) / 60:.1f}분. 재현 {sum(r['reproduced'] for r in rows)}/{len(rows)}"]
    for s in (0, 1, 2):
        sub = [r for r in rows if r["seed"] == s]
        lines.append(f"- 시드 {s}: 체력이 준 뒤의 판단 {sum(r['drop_decisions'] for r in sub)}, 가렸을 때 행동이 바뀐 판단 "
                     f"{sum(r['changed'] for r in sub)}, 총변동거리 최대 {max(r['tv_max'] for r in sub):.3g}")
    text = "\n".join(lines)
    print(text)
    (OUT / "mask_check.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
