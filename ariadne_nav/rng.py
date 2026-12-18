"""시드 하나를 용도별 난수 스트림으로 나눈다.

위험 전개는 에이전트와 무관한 스트림을 쓰기 때문에, 같은 시드면 어떤 에이전트를
넣어도 같은 위험 전개를 겪는다. 숨은 정보만 바꾼 판을 만들 수 있도록 위험 스트림은
따로 시드를 받을 수 있다.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass

import numpy as np

_NAMES = ("terrain", "hazards", "zone", "sensing", "agent")


@dataclass
class Streams:
    terrain: np.random.Generator
    zone: np.random.Generator
    sensing: np.random.Generator
    agent: np.random.Generator
    hazards: np.random.SeedSequence

    def hazard_rngs(self, name: str) -> tuple[np.random.Generator, np.random.Generator]:
        """위험 하나가 쓸 (배치용, 전개용) 난수. 이름으로 정하므로 목록이 바뀌어도 그대로다."""
        root = self.hazards
        key = (*root.spawn_key, zlib.crc32(name.encode("utf-8")))
        place, evolve = np.random.SeedSequence(root.entropy, spawn_key=key).spawn(2)
        return np.random.default_rng(place), np.random.default_rng(evolve)


def make_streams(seed: int, hidden_seed: int | None = None, attempt: int = 0) -> Streams:
    """hidden_seed를 주면 숨은 위험의 배치·전개만 다른 판을 만든다.

    attempt는 맵 생성 규칙을 만족하지 못해 판을 다시 만들 때 올린다.
    """
    root = np.random.SeedSequence(seed if attempt == 0 else [seed, attempt])
    children = root.spawn(len(_NAMES))
    seqs = dict(zip(_NAMES, children))
    hazards = seqs["hazards"]
    if hidden_seed is not None:
        hazards = np.random.SeedSequence(hidden_seed).spawn(len(_NAMES))[1]
    return Streams(
        terrain=np.random.default_rng(seqs["terrain"]),
        zone=np.random.default_rng(seqs["zone"]),
        sensing=np.random.default_rng(seqs["sensing"]),
        agent=np.random.default_rng(seqs["agent"]),
        hazards=hazards,
    )
