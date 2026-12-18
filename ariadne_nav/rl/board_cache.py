"""학습 판 캐시. 출발지 판정(신이 살 수 있는가)을 한 번만 하고 기록해 둔다.

판을 만들 때 가장 오래 걸리는 것은 출발 후보마다 신이 살 수 있는지 보는 탐색이다 (보통 1초
안쪽, 화생방 900064는 16분). 학습은 판을 수만 번 새로 만들므로, 판정을 미리 한 번 해서 기록하고
학습 중에는 재생한다. 지형·위험·출발지·목표는 진짜 탐색으로 만든 판과 같고 신의 탐색만 건너뛴다.
신의 탐색은 위험을 복사해서 돌리므로 건너뛰어도 판이 바뀌지 않는다. `verify`가 이를 확인한다.

실행 (PC):
  python -m ariadne_nav.rl.board_cache build --role train
  python -m ariadne_nav.rl.board_cache build --role validation
  python -m ariadne_nav.rl.board_cache verify --role train --count 20
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ariadne_nav.config import load_config
from ariadne_nav.core.board import Cell
from ariadne_nav.core.world import World
from ariadne_nav.rl.settings import load_rl_config, seed_range

CACHE_DIR = Path(__file__).resolve().parents[2] / "outputs" / "rl" / "board_cache"
CACHE_SCHEMA = 2  # 판정 기록은 설정(YAML)뿐 아니라 판을 만드는 코드(엔진 지문)에도 묶인다.


def engine_hash(package_dir: Path | None = None) -> str:
    """Fingerprint map generation, hazards, sensing and survival rules.

    Paths are relative and newlines normalized so Windows and Linux copies agree.
    Policy and observation-only edits do not invalidate spawn judgments.
    """
    root = package_dir or Path(__file__).resolve().parents[1]
    files = [root / "rng.py", root / "config.py"]
    for name in ("core", "terrain", "hazards", "sensing"):
        files.extend((root / name).rglob("*.py"))
    digest = hashlib.sha256()
    for path in sorted(files):
        digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()


def cache_metadata(scenario: str) -> dict[str, Any]:
    return {
        "schema": CACHE_SCHEMA,
        "scenario": scenario,
        "config_hash": config_hash(scenario),
        "engine_hash": engine_hash(),
    }


def _check_metadata(scenario: str, meta: Path) -> None:
    if not meta.exists():
        raise ValueError(f"캐시 메타데이터가 없습니다: {meta}. 새 캐시 폴더에서 build를 돌리세요")
    saved = json.loads(meta.read_text(encoding="utf-8"))
    expected = cache_metadata(scenario)
    changed = [key for key, value in expected.items() if saved.get(key) != value]
    if changed:
        raise ValueError(f"{scenario} 캐시가 현재 구현과 다릅니다 ({', '.join(changed)}). "
                         "새 캐시 폴더에서 다시 build하세요. 기존 캐시는 덮어쓰지 않습니다")


@dataclass(frozen=True)
class Verdict:
    attempt: int  # 몇 번째로 만든 판에서 출발지를 찾았는가 (0부터). -1이면 판을 못 만든 시드
    pos: Cell


class ReplayWorld(World):
    """기록한 출발지 판정을 재생하는 판. 그 밖의 코드는 World와 같다."""

    def __init__(self, cfg: dict[str, Any], seed: int, verdict: Verdict, hidden_seed: int | None = None):
        if verdict.attempt < 0:
            raise ValueError(f"시드 {seed}: 판을 만들지 못한 시드라 재생할 수 없습니다")
        self._verdict = verdict
        super().__init__(cfg, seed, hidden_seed)
        self.rerolls = verdict.attempt

    def _generate(self, seed: int, hidden_seed: int | None, attempt: int) -> None:
        # 앞서 실패한 판은 건너뛰고 출발지를 찾은 판을 바로 만든다. 판마다 난수가 따로라 결과가 같다.
        super()._generate(seed, hidden_seed, self._verdict.attempt)

    def _spawn_judge(self, rules: dict[str, Any]):
        target = self._verdict.pos
        return lambda cell: cell == target

    def _place_spawn_by_rules(self, rules: dict[str, Any]) -> bool:
        if not super()._place_spawn_by_rules(rules):
            raise RuntimeError(f"시드 {self.seed}: 기록한 출발지가 후보에 없습니다. 판 코드가 바뀌었으면 캐시를 다시 만드세요")
        return True


def config_hash(scenario: str) -> str:
    """판을 정하는 설정의 지문. 관측·보상 설정은 판과 무관해서 뺀다."""
    cfg = load_config(scenario)
    for key in ("obs", "reward"):
        cfg.pop(key, None)
    text = json.dumps(cfg, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:12]


def _paths(scenario: str, root: Path) -> tuple[Path, Path]:
    return root / f"{scenario}.csv", root / f"{scenario}.json"


def _record(task: tuple[str, int]) -> tuple[str, int, int, int, int, float]:
    scenario, seed = task
    start = time.perf_counter()
    try:
        world = World(load_config(scenario), seed)
        attempt, (r, c) = world.rerolls, world.pos
    except RuntimeError:
        attempt, r, c = -1, -1, -1
    return scenario, seed, attempt, int(r), int(c), time.perf_counter() - start


def load(scenario: str, root: Path = CACHE_DIR) -> dict[int, Verdict]:
    rows, meta = _paths(scenario, root)
    if not rows.exists():
        raise FileNotFoundError(f"판 캐시가 없습니다: {rows}. 먼저 build를 돌리세요")
    _check_metadata(scenario, meta)
    verdicts: dict[int, Verdict] = {}
    with rows.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            verdicts[int(row["seed"])] = Verdict(int(row["attempt"]), (int(row["row"]), int(row["col"])))
    return verdicts


def usable_seeds(verdicts: dict[int, Verdict], seeds: range) -> list[int]:
    """캐시에 있고 판을 만들 수 있었던 시드. 빠진 시드가 있으면 에러를 낸다."""
    missing = [s for s in seeds if s not in verdicts]
    if missing:
        raise ValueError(f"캐시에 없는 시드 {len(missing)}개 (처음: {missing[:3]}). build를 끝까지 돌리세요")
    usable = [s for s in seeds if verdicts[s].attempt >= 0]
    if not usable:
        raise ValueError("사용 가능한 판이 없습니다. 빈 학습·검증 표본으로 진행할 수 없습니다")
    return usable


def build(scenarios: list[str], seeds: range, workers: int, root: Path = CACHE_DIR) -> None:
    """판정을 기록한다. 이미 기록한 시드는 건너뛰므로 끊겨도 이어서 돌릴 수 있다."""
    root.mkdir(parents=True, exist_ok=True)
    tasks = []
    for scenario in scenarios:
        rows, meta = _paths(scenario, root)
        done: set[int] = set()
        if rows.exists():
            _check_metadata(scenario, meta)
            with rows.open(newline="", encoding="utf-8") as f:
                done = {int(r["seed"]) for r in csv.DictReader(f)}
        else:
            meta.write_text(json.dumps(cache_metadata(scenario)), encoding="utf-8")
            rows.write_text("seed,attempt,row,col,seconds\n", encoding="utf-8")
        tasks += [(scenario, s) for s in seeds if s not in done]
    print(f"기록할 판 {len(tasks)}개, 프로세스 {workers}개", flush=True)

    files = {s: _paths(s, root)[0].open("a", newline="", encoding="utf-8") for s in scenarios}
    started = time.perf_counter()
    slow: list[tuple[float, str, int]] = []
    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_record, t) for t in tasks]
            for count, future in enumerate(as_completed(futures), start=1):
                scenario, seed, attempt, r, c, seconds = future.result()
                files[scenario].write(f"{seed},{attempt},{r},{c},{seconds:.2f}\n")
                files[scenario].flush()
                if seconds > 30:
                    slow.append((seconds, scenario, seed))
                if count % 500 == 0 or count == len(tasks):
                    print(f"{count}/{len(tasks)} 판, {time.perf_counter() - started:.0f}초", flush=True)
    finally:
        for f in files.values():
            f.close()
    for seconds, scenario, seed in sorted(slow, reverse=True)[:10]:
        print(f"오래 걸린 판: {scenario}/{seed} {seconds:.0f}초")


def same_world(a: World, b: World) -> list[str]:
    """두 판이 다른 곳. 같으면 빈 목록."""
    diffs = []
    if (a.pos, a.goal, a.rerolls, a.spawn_tries) != (b.pos, b.goal, b.rerolls, b.spawn_tries):
        diffs.append(f"출발지 {a.pos}/{b.pos}, 목표 {a.goal}/{b.goal}, 다시 만든 횟수 {a.rerolls}/{b.rerolls}, 후보 {a.spawn_tries}/{b.spawn_tries}")
    for name in ("terrain", "height_m", "move_cost"):
        if not np.array_equal(getattr(a.board, name), getattr(b.board, name)):
            diffs.append(name)
    if len(a.layers) != len(b.layers):
        return diffs + ["위험 수"]
    for la, lb in zip(a.layers, b.layers):
        for key, value in vars(la).items():
            if isinstance(value, np.ndarray) and not np.array_equal(value, getattr(lb, key)):
                diffs.append(f"{la.spec.name}.{key}")
    return diffs


def verify(scenarios: list[str], seeds: list[int], root: Path = CACHE_DIR) -> bool:
    """진짜 탐색으로 만든 판과 재생한 판이 같은지 본다."""
    ok = True
    for scenario in scenarios:
        verdicts = load(scenario, root)
        cfg = load_config(scenario)
        for seed in seeds:
            if verdicts[seed].attempt < 0:
                continue
            diffs = same_world(World(cfg, seed), ReplayWorld(cfg, seed, verdicts[seed]))
            if diffs:
                ok = False
                print(f"다름 {scenario}/{seed}: {', '.join(diffs[:5])}")
        print(f"{scenario}: 판 {len(seeds)}개 비교 끝", flush=True)
    print("모두 같음" if ok else "다른 판이 있음")
    return ok


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("build", "verify"))
    parser.add_argument("--config", default="ppo_main")
    parser.add_argument("--role", choices=("train", "validation", "compare", "holdout"), default="train")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--count", type=int, default=20, help="verify에서 비교할 판 수 (시나리오마다)")
    args = parser.parse_args()

    cfg = load_rl_config(args.config)
    seeds = seed_range(cfg, args.role)
    scenarios = cfg["train_scenarios"]
    if args.command == "build":
        build(scenarios, seeds, args.workers or max(1, (os.cpu_count() or 2) - 1))
    else:
        pick = np.random.default_rng(0).choice(np.array(seeds), size=min(args.count, len(seeds)), replace=False)
        raise SystemExit(0 if verify(scenarios, sorted(int(s) for s in pick)) else 1)


if __name__ == "__main__":
    main()
