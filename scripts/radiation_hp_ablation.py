"""Evaluate the direct use of H's health-change input on archived radiation validation boards."""
import copy
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ariadne_nav.env.ariadne_env import AriadneEnv
from ariadne_nav.eval.step5_diag import _factory
from ariadne_nav.rl import board_cache
from ariadne_nav.rl.agent import PPOAgent
from ariadne_nav.rl.settings import load_rl_config

RESULTS = ROOT / "docs" / "results"


@lru_cache(maxsize=3)
def agent_for(seed):
    return PPOAgent(ROOT / "outputs" / "rl" / f"split_H_hpchange_seed{seed}" / "final.zip")


def hidden(obs):
    state = obs["self"].copy()
    state[-1] = 0
    return dict(obs, self=state)


def probabilities(agent, obs, mask):
    import torch

    policy = agent.model.policy
    with torch.no_grad():
        tensor, _ = policy.obs_to_tensor(obs)
        dist = policy.get_distribution(tensor, action_masks=mask[None, :])
        return dist.distribution.probs[0].cpu().numpy().astype(float)


def finish_hidden(env, action, agent):
    obs, _, done, _, info = env.step(action)
    while not done:
        action = agent.act(hidden(obs), info)
        obs, _, done, _, info = env.step(action)
    return env.world.outcome.name, int(env.world.t)


def run(task):
    seed, board, verdict, expected_out, expected_ticks = task
    agent = agent_for(seed)
    env = AriadneEnv("radiation", load_rl_config("ppo_split_hpchange")["overrides"])
    env.world_factory = _factory(verdict)
    obs, info = env.reset(seed=board)
    exposed = switched = lower = equal = higher = 0
    tv_sum = tv_max = 0.0
    hidden_end = None
    done = False
    while not done:
        if obs["self"][-1] < 0:
            exposed += 1
            p = probabilities(agent, obs, info["action_mask"])
            q = probabilities(agent, hidden(obs), info["action_mask"])
            action, masked = int(p.argmax()), int(q.argmax())
            tv = 0.5 * abs(p - q).sum()
            tv_sum += tv
            tv_max = max(tv_max, tv)
            if action != masked:
                switched += 1
                # Column 10 is the encoded public path-risk sum used by H.
                actual_risk, masked_risk = obs["cand"][[action, masked], 10]
                lower += int(actual_risk < masked_risk)
                equal += int(actual_risk == masked_risk)
                higher += int(actual_risk > masked_risk)
                if hidden_end is None:
                    hidden_end = finish_hidden(copy.deepcopy(env), masked, agent)
        else:
            action = agent.act(obs, info)
        obs, _, done, _, info = env.step(action)
    end = (env.world.outcome.name, int(env.world.t))
    if end != (expected_out, expected_ticks):
        raise ValueError(f"Archive mismatch on {seed}/{board}: {end} vs {(expected_out, expected_ticks)}")
    masked_out, masked_ticks = hidden_end or end
    return dict(seed=seed, board=board, outcome=end[0], ticks=end[1], masked_outcome=masked_out,
                masked_ticks=masked_ticks, damage_decisions=exposed, changed=switched,
                lower_with_input=lower, equal_with_input=equal, higher_with_input=higher,
                tv_sum=tv_sum, tv_max=tv_max)


def main():
    verdicts = board_cache.load("radiation")
    with (RESULTS / "2026-11-26_hp_change_episodes.csv").open(encoding="utf-8-sig", newline="") as f:
        archive = {(r["method"], int(r["seed"])): r for r in csv.DictReader(f) if r["scenario"] == "radiation"}
    tasks = []
    for seed in range(3):
        for board in range(2_000_000, 2_000_100):
            ref = archive[(f"ppo@H_s{seed}_det", board)]
            tasks.append((seed, board, verdicts[board], ref["outcome"], int(ref["ticks"])))
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = []
        for i, row in enumerate(pool.map(run, tasks, chunksize=1), start=1):
            rows.append(row)
            if i % 50 == 0:
                print(f"{i}/{len(tasks)} reproduced", flush=True)
    dest = RESULTS / "2026-11-27_radiation_hp_ablation.csv"
    temporary = dest.with_suffix(".partial")
    with temporary.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(dest)


if __name__ == "__main__":
    main()
