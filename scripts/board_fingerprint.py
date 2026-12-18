"""판 지문을 만든다. 같은 시드의 판이 컴퓨터마다 같은지 볼 때 쓴다.

실행: python scripts/board_fingerprint.py 저장할파일.json [시나리오 ...]
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ariadne_nav.config import load_config  # noqa: E402
from ariadne_nav.core.world import World  # noqa: E402

BOARDS = ("retreat", "cbrn", "urban", "radiation")
SEEDS = (range(900000, 900200), range(910000, 910200))


def digest(values: np.ndarray) -> str:
    # 소수는 마지막 자리가 컴퓨터마다 달라도 판은 같을 수 있어서 반올림해서 잰다
    if values.dtype.kind == "f":
        values = np.round(values.astype(np.float64), 4) + 0.0
    return hashlib.md5(values.tobytes()).hexdigest()[:10]


def fingerprint(world: World) -> dict[str, object]:
    row: dict[str, object] = {
        "pos": [int(v) for v in world.pos],
        "goal": str(world.goal),
        "rerolls": world.rerolls,
        "tries": world.spawn_tries,
        "terrain": digest(world.board.terrain),
        "height": digest(world.board.height_m),
        "cost": digest(world.board.move_cost),
    }
    for layer in world.layers:
        arrays = {k: v for k, v in sorted(vars(layer).items()) if isinstance(v, np.ndarray)}
        row[layer.spec.name] = {k: digest(v) for k, v in arrays.items()}
    return row


def main() -> None:
    target = Path(sys.argv[1])
    target.parent.mkdir(parents=True, exist_ok=True)
    result: dict[str, object] = {"machine": platform.platform(), "numpy": np.__version__}
    for name in sys.argv[2:] or BOARDS:
        cfg = load_config(name)
        for seeds in SEEDS:
            for seed in seeds:
                result[f"{name}/{seed}"] = fingerprint(World(cfg, seed))
            print(name, seeds[0], flush=True)
            target.write_text(json.dumps(result, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    print("DONE", len(result) - 2)


if __name__ == "__main__":
    main()
