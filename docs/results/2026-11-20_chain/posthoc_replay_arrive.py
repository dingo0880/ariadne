"""사후 확인용 (사전 기록 밖): 분석 A와 같은 판·같은 Greedy 행동을 다시 돌려 후보마다 도착 시간을 기록한다.
라벨은 계산하지 않는다 (오라클 없음). 결과는 auc CSV와 (scenario, seed, decision, cand)로 붙인다."""
import csv, sys, time
from ariadne_nav.agents.chain_survival import ChainSurvival
from ariadne_nav.agents.greedy import Greedy
from ariadne_nav.env.ariadne_env import AriadneEnv

out = sys.argv[1]
with open(out, "w", newline="") as f:
    wr = csv.writer(f); wr.writerow(["scenario", "seed", "decision", "cand", "arrive", "left", "t"])
    for scen in sys.argv[2:]:
        t0 = time.time()
        env = AriadneEnv(scen); greedy, cs = Greedy(env.cfg), ChainSurvival(env.cfg, lookahead=False)
        for seed in range(100):
            obs, info = env.reset(seed=seed); done, k = False, 0
            while not done:
                sc = cs.scores(info)
                for a, ar, lf in zip(sc["allowed"].tolist(), sc["arrive"].tolist(), sc["left"].tolist()):
                    wr.writerow([scen, seed, k, a, ar, lf, env.world.t])
                obs, _, done, _, info = env.step(greedy.act(obs, info)); k += 1
        print(scen, f"{time.time()-t0:.0f}s", flush=True)
