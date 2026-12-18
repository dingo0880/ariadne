"""빠른 버전을 최종 평가 판(시드 940000번대) 일부에서 돌려, 고정본 escape_v4의 저장 결과와 같은지 본다."""
import csv
from ariadne_nav.env.ariadne_env import AriadneEnv
from escape_count_v4_fast import EscapeCountV4Fast

EVAL = "/home/claude/ariadne/docs/results/2026-11-23_chain2"
BOARDS = {"cqb": range(940000, 940010), "fire": range(940000, 940005), "radiation": range(940000, 940003),
          "cbrn": range(940000, 940003), "retreat": range(940000, 940003), "urban": range(940000, 940003)}
n = same = 0
for scen, seeds in BOARDS.items():
    saved = {int(r["seed"]): r for r in csv.DictReader(open(f"{EVAL}/2026-11-24_{scen}__escape_v4__940000.csv", encoding="utf-8"))}
    for seed in seeds:
        env = AriadneEnv(scen)
        agent = EscapeCountV4Fast(env.cfg, float(env.cfg["escape"]["forward_share"]))
        obs, info = env.reset(seed=seed)
        done, k = False, 0
        while not done:
            obs, _, done, _, info = env.step(agent.act(obs, info)); k += 1
        r = saved[seed]
        now = (env.world.outcome.name, str(env.world.t), f"{env.world.hp:.1f}", str(k))
        old = (r["outcome"], r["ticks"], r["hp"], r["decisions"])
        n += 1; same += now == old
        if now != old:
            print("다름", scen, seed, old, now, flush=True)
print(f"최종 평가 판 {n}개 중 {same}개가 고정본 escape_v4 저장 결과와 같음 (결과·틱·체력·판단 수)", flush=True)
