"""배그 재현 판(에란겔)의 지형을 만든다 (11/29). 학습에는 쓰지 않는다.

- 물·길·숲: 공식 지도 그림(pubg/api-assets, Erangel 819×819)의 색으로 칸마다 나눈다.
- 고도: 보정용 경기(`manifest.csv`의 split = calibration)의 선수 위치 z로 만든다.
  착지(`LogParachuteLanding`) 뒤, 차량 밖, 사람·봇 선수의 위치만 쓴다. 칸마다 낮은 분위수를 써서 건물 위층을 뺀다.
  위치가 없는 칸은 주변 값으로 채운다. 평가용 경기는 쓰지 않는다.
- 좌표: 기록은 cm이고 판 전체가 0~816000이다. 그림과 판은 왼쪽 위가 (0, 0), 아래로 y가 는다.

실행:
  python scripts/pubg_build_map.py --image <그림 경로>
결과: outputs/pubg/erangel_<size>.npz, 확인 그림 outputs/pubg/erangel_<size>_check.png
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter, generic_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ariadne_nav.core.board import Terrain  # noqa: E402

PUBG = ROOT / "outputs" / "pubg"
MAP_CM = 816000.0
PLAYER_TYPES = ("user", "user_ai")


def classify_pixels(im: np.ndarray) -> dict[str, np.ndarray]:
    """그림 픽셀마다 물·길 여부. 값은 그림을 보고 정한 가정값이다."""
    rgb = im[..., :3].astype(np.int32)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    hi, lo = rgb.max(-1), rgb.min(-1)
    water = (b - r > 15) & (g - r > 8)
    road = (hi >= 140) & (hi - lo <= 45)  # 밝고 색이 옅다: 길, 다리, 건물
    green = (g - (r + b) / 2.0)  # 숲은 땅보다 푸르고 어둡다
    bright = rgb.mean(-1)
    return {"water": water & ~road, "road": road, "green": green, "bright": bright, "dark": hi < 35}


def block_mean(a: np.ndarray, size: int) -> np.ndarray:
    """그림을 size×size 칸으로 평균 낸다 (칸 경계가 픽셀 사이에 걸치면 겹친 면적으로 나눈다)."""
    h, w = a.shape
    ys = np.linspace(0, h, size + 1)
    xs = np.linspace(0, w, size + 1)
    # 픽셀마다 칸 번호를 매겨 더한다 (경계 픽셀은 가운데가 속한 칸)
    ry = np.minimum((np.arange(h) + 0.5) * size / h, size - 1).astype(int)
    rx = np.minimum((np.arange(w) + 0.5) * size / w, size - 1).astype(int)
    total = np.zeros((size, size))
    count = np.zeros((size, size))
    np.add.at(total, (ry[:, None].repeat(w, 1), rx[None, :].repeat(h, 0)), a.astype(np.float64))
    np.add.at(count, (ry[:, None].repeat(w, 1), rx[None, :].repeat(h, 0)), 1.0)
    del ys, xs
    return total / np.maximum(count, 1.0)


def terrain_grid(im: np.ndarray, size: int, road_share: float, water_share: float, forest_quantile: float) -> np.ndarray:
    px = classify_pixels(im)
    water = block_mean(px["water"], size) >= water_share
    # 그림 구석의 아주 어두운 바다는 색으로 안 잡힌다. 섬은 판 가장자리에 닿지 않으므로 가장자리 띠에서만 물로 본다
    band = max(1, size * 12 // 256)
    edge = np.zeros((size, size), dtype=bool)
    edge[:band, :] = edge[-band:, :] = edge[:, :band] = edge[:, -band:] = True
    water |= edge & (block_mean(px["dark"], size) >= 0.5)
    road = block_mean(px["road"], size) >= road_share
    green = block_mean(px["green"], size)
    bright = block_mean(px["bright"], size)
    land = ~water & ~road
    # 숲: 땅 칸 중 푸르고 어두운 쪽. 그림에 숲 경계가 따로 없어서 분위수로 정한다 (가정값)
    score = green - 0.5 * (bright - np.median(bright[land]))
    cut = np.quantile(score[land], 1.0 - forest_quantile)
    forest = land & (score >= cut)
    terrain = np.full((size, size), int(Terrain.GRASS), dtype=np.int8)
    terrain[forest] = int(Terrain.FOREST)
    terrain[water] = int(Terrain.WATER)
    terrain[road] = int(Terrain.ROAD)  # 물 위의 길 = 다리
    return terrain


def landing_positions(files: list[Path]) -> np.ndarray:
    """보정용 경기에서 착지 뒤, 차량 밖 선수 위치 (x, y, z) cm."""
    out = []
    for f in files:
        events = json.loads(gzip.open(f, "rt", encoding="utf-8").read())
        landed: dict[str, str] = {}
        for e in events:
            if e["_T"] == "LogParachuteLanding":
                c = e["character"]
                landed.setdefault(c["name"], e["_D"])
        for e in events:
            if e["_T"] != "LogPlayerPosition":
                continue
            c = e["character"]
            if c.get("type") not in PLAYER_TYPES or c.get("isInVehicle"):
                continue
            t = landed.get(c["name"])
            if t is None or e["_D"] <= t:
                continue
            loc = c["location"]
            out.append((loc["x"], loc["y"], loc["z"]))
    return np.asarray(out, dtype=np.float64)


def height_grid(pos: np.ndarray, size: int, quantile: float, min_samples: int, smooth_cells: float,
                spike_m: float) -> tuple[np.ndarray, np.ndarray]:
    """칸마다 z의 낮은 분위수 (m). 위치가 없는 칸은 보간한다. 두 번째 값은 위치가 있던 칸."""
    cell = MAP_CM / size
    ix = np.clip((pos[:, 0] // cell).astype(int), 0, size - 1)
    iy = np.clip((pos[:, 1] // cell).astype(int), 0, size - 1)
    z = pos[:, 2] / 100.0
    key = iy * size + ix
    order = np.argsort(key, kind="stable")
    key, z = key[order], z[order]
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    ends = np.r_[starts[1:], key.size]
    grid = np.full(size * size, np.nan)
    for s, e in zip(starts, ends):
        if e - s >= min_samples:
            grid[key[s]] = np.quantile(z[s:e], quantile)
    grid = grid.reshape(size, size)
    # 튀는 칸 빼기: 주변(5×5) 알려진 칸의 중앙값보다 spike_m 넘게 높으면 공중 위치가 섞인 칸으로 본다
    med = generic_filter(grid, np.nanmedian, size=5, mode="constant", cval=np.nan)
    grid[np.isfinite(med) & (grid - med > spike_m)] = np.nan
    known = np.isfinite(grid)
    yy, xx = np.mgrid[0:size, 0:size]
    pts = np.column_stack([yy[known], xx[known]])
    filled = griddata(pts, grid[known], (yy, xx), method="linear")
    near = griddata(pts, grid[known], (yy, xx), method="nearest")
    filled = np.where(np.isfinite(filled), filled, near)
    if smooth_cells > 0:
        filled = gaussian_filter(filled, smooth_cells)
    return filled.astype(np.float32), known


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--road-share", type=float, default=0.2)
    parser.add_argument("--water-share", type=float, default=0.5)
    parser.add_argument("--forest-quantile", type=float, default=0.18)
    parser.add_argument("--z-quantile", type=float, default=0.1)
    parser.add_argument("--min-samples", type=int, default=3)
    parser.add_argument("--smooth-cells", type=float, default=1.0)
    parser.add_argument("--spike-m", type=float, default=40.0)
    parser.add_argument("--reuse-positions", action="store_true", help="저장해 둔 보정용 위치를 쓴다")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    from skimage.io import imread

    im = imread(args.image)
    terrain = terrain_grid(im, args.size, args.road_share, args.water_share, args.forest_quantile)
    rows = list(csv.DictReader(open(PUBG / "manifest.csv", encoding="utf-8")))
    calib = [ROOT / r["file"].replace("\\", "/") for r in rows if r["split"] == "calibration"]
    cache = PUBG / "calibration_positions.npy"
    pos = np.load(cache).astype(np.float64) if args.reuse_positions and cache.exists() else landing_positions(calib)
    height, known = height_grid(pos, args.size, args.z_quantile, args.min_samples, args.smooth_cells, args.spike_m)
    np.save(PUBG / "calibration_positions.npy", pos.astype(np.float32))  # 다시 만들 때 기록을 다시 읽지 않게
    cell_m = MAP_CM / args.size / 100.0
    meta = {"source_image": args.image.name, "calibration_matches": len(calib), "positions": int(len(pos)), "cell_m": cell_m,
            **{k: v for k, v in vars(args).items() if k != "image"}}
    out = PUBG / f"erangel_{args.size}.npz"
    np.savez_compressed(out, height_m=height, terrain=terrain, known=known, meta=json.dumps(meta))
    frac = {t.name: float(np.mean(terrain == int(t))) for t in (Terrain.GRASS, Terrain.ROAD, Terrain.FOREST, Terrain.WATER)}
    land = terrain != int(Terrain.WATER)
    print(f"{out.name}: 칸 {cell_m:.3f}m, 지형 비율 {({k: round(v, 3) for k, v in frac.items()})}")
    print(f"고도: 보정용 {len(calib)}경기, 위치 {len(pos)}개, 위치가 있던 칸 {known.mean():.1%} (땅 칸의 {known[land].mean():.1%}), "
          f"땅 고도 {np.percentile(height[land], [1, 50, 99]).round(1)} m")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(18, 6.2))
    ax[0].imshow(im[..., :3])
    ax[0].set_title("official map")
    cmap = matplotlib.colors.ListedColormap(["#DCE9C2", "#F4EBD3", "#4C8560", "#5FA6CF"])
    ax[1].imshow(terrain, cmap=cmap, vmin=0, vmax=3, interpolation="nearest")
    ax[1].set_title("terrain (grass/road/forest/water)")
    hs = ax[2].imshow(np.where(land, height, np.nan), cmap="terrain")
    ax[2].contour(known, levels=[0.5], colors="k", linewidths=0.2)
    fig.colorbar(hs, ax=ax[2], fraction=0.046)
    ax[2].set_title("height m (from calibration z)")
    for a in ax:
        a.set_xticks([])
        a.set_yticks([])
    fig.tight_layout()
    fig.savefig(PUBG / f"erangel_{args.size}_check.png", dpi=110)
    print("확인 그림:", PUBG / f"erangel_{args.size}_check.png")


if __name__ == "__main__":
    main()
