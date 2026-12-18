"""GPT의 EscapeCountV4Fast가 고정본 EscapeCountV4와 같은 판단을 하는지 따로 확인한다.
1) 같은 상태에서 두 방법의 판단을 매번 비교 (개발 시드, 6개 시나리오)
2) 빠른 버전만 따로 돌려 경로·끝 상태가 1)과 같은지 (GPT 검증은 원본만 따로 돌렸다)
사용: my_check.py 시나리오,시나리오 시작시드 개수"""
import sys, time
import numpy as np
from ariadne_nav.agents.escape_count_v4 import EscapeCountV4
from ariadne_nav.env.ariadne_env import AriadneEnv
from escape_count_v4_fast import EscapeCountV4Fast

scens, start, count = sys.argv[1].split(","), int(sys.argv[2]), int(sys.argv[3])
for scen in scens:
    nd = mism = 0
    t_orig = t_fast = 0.0
    bad_alone = []
    for seed in range(start, start + count):
        env = AriadneEnv(scen)
        fs = float(env.cfg["escape"]["forward_share"])
        a, b = EscapeCountV4(env.cfg, fs), EscapeCountV4Fast(env.cfg, fs)
        obs, info = env.reset(seed=seed)
        done = False
        while not done:
            t0 = time.perf_counter(); x = a.act(obs, info); t1 = time.perf_counter(); y = b.act(obs, info); t2 = time.perf_counter()
            t_orig += t1 - t0; t_fast += t2 - t1; nd += 1
            if x != y:
                mism += 1
                print("판단 다름", scen, seed, info["t"], x, y, flush=True)
            obs, _, done, _, info = env.step(x)
        paired = (env.world.outcome.name, env.world.t, round(env.world.hp, 9), tuple(map(tuple, env.world.trail)))

        # 빠른 버전 혼자
        env = AriadneEnv(scen)
        c = EscapeCountV4Fast(env.cfg, fs)
        obs, info = env.reset(seed=seed)
        done = False
        while not done:
            obs, _, done, _, info = env.step(c.act(obs, info))
        alone = (env.world.outcome.name, env.world.t, round(env.world.hp, 9), tuple(map(tuple, env.world.trail)))

        if alone != paired:
            bad_alone.append(seed)
    print(f"{scen}: 판 {count}개, 판단 {nd}번 중 다름 {mism}번, 빠른 버전 단독 실행 경로 다름 {bad_alone or '없음'}, "
          f"평균 판단 시간 v4 {1000*t_orig/nd:.1f}ms → fast {1000*t_fast/nd:.1f}ms ({100*(1-t_fast/t_orig):.0f}% 줄어듦)", flush=True)
