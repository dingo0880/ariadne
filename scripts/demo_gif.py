"""5장 시연 영상: 같은 판에서 Greedy와 ChainSurvival(d1). 프레임을 모아 두고 나중에 자르고 붙인다."""
import pickle
import sys
from pathlib import Path

from ariadne_nav.eval.runner import play
from ariadne_nav.viz.episode import panel_frame

scenario, seed, stride, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
result = {}
for method, name in (("greedy", "Greedy"), ("chain_d1", "ChainSurvival")):
    frames = []

    def draw(world, name=name):
        if world.t % stride == 0 or world.done:
            frames.append(panel_frame(world, name))

    ep, env, _ = play(scenario, method, seed, None, on_tick=draw)
    print(method, ep.outcome.name, ep.ticks, ep.killer, len(frames), frames[0].shape, flush=True)
    result[method] = {"frames": frames, "outcome": ep.outcome.name, "ticks": ep.ticks}
out.write_bytes(pickle.dumps(result))
