"""3장 시나리오 영상: ChainSurvival이 한 판을 지나가는 모습(신 보기). 지도 부분만 잘라 GIF로 저장한다."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from ariadne_nav.eval.runner import play
from ariadne_nav.viz.episode import panel_frame

scenario, seed, stride, out, max_w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4]), int(sys.argv[5])
BG = np.array([247, 243, 234])
frames = []


def draw(world):
    if world.t % stride == 0 or world.done:
        frames.append(panel_frame(world, ""))


ep, env, _ = play(scenario, "chain_d1", seed, None, on_tick=draw)
print(scenario, seed, ep.outcome.name, ep.ticks, len(frames), frames[0].shape, flush=True)
# 지도 부분만: 제목(위)과 범례(아래)를 빼고 바탕색이 아닌 영역
ref = frames[-1].astype(int)
diff = np.abs(ref - BG).sum(axis=2) > 30
h = ref.shape[0]
rows = np.flatnonzero(diff[:, :].any(axis=1))
band = diff.copy()
band[: int(h * 0.11)] = False
# 범례 줄은 지도보다 아래에 떨어져 있다: 가장 큰 연속 구간을 지도로 본다
r = np.flatnonzero(band.any(axis=1))
gaps = np.flatnonzero(np.diff(r) > 8)
segs = np.split(r, gaps + 1)
seg = max(segs, key=len)
y0, y1 = seg[0], seg[-1] + 1
c = np.flatnonzero(band[y0:y1].any(axis=0))
x0, x1 = c[0], c[-1] + 1
imgs = []
for f in frames:
    im = Image.fromarray(f[y0:y1, x0:x1])
    if im.width > max_w:
        im = im.resize((max_w, round(im.height * max_w / im.width)), Image.LANCZOS)
    imgs.append(im.convert("P", palette=Image.Palette.ADAPTIVE, colors=200))
imgs[0].save(out, save_all=True, append_images=imgs[1:], duration=[160] * (len(imgs) - 1) + [2000], loop=0, optimize=True)
print("saved", out, imgs[0].size, out.stat().st_size, flush=True)
