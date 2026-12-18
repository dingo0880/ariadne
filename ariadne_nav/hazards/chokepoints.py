"""길목 점수. 안전구역 쪽으로 가는 길을 여러 번 그려 많이 지나가는 칸을 찾는다.

목표 가까이는 길이 모여서 저절로 많이 지나가므로, 목표까지의 거리를 곱해 그 효과를 뺀다.
탁 트인 곳은 길이 흩어져서 낮고, 물이나 숲 사이의 좁은 곳은 길이 몰려서 높다.
"""

from __future__ import annotations

import numpy as np
from ariadne_nav.core.board import Board
from ariadne_nav.core.moves import MoveGraph


def chokepoint_map(
    board: Board,
    start_mask: np.ndarray,
    focus: tuple[float, float],
    samples: int,
    rounds: int,
    keep_out_m: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(길목 점수, 흐름의 세로 성분, 가로 성분)을 돌려준다."""
    h, w = board.shape
    passable = board.passable
    counts = np.zeros(board.shape)
    flow_y = np.zeros(board.shape)
    flow_x = np.zeros(board.shape)
    starts = np.argwhere(passable & start_mask)

    yy, xx = np.mgrid[0:h, 0:w]
    distance = np.hypot(yy - focus[0], xx - focus[1])
    goal = np.unravel_index(np.where(passable, distance, np.inf).argmin(), board.shape)
    if len(starts) == 0:
        return counts, flow_y, flow_x

    graph = MoveGraph(board.move_cost, board.blocked_steps, board.links)
    target = (int(goal[0]), int(goal[1]))
    for _ in range(rounds):
        # 같은 길만 그리지 않게 비용을 조금씩 흔든다
        cost = board.move_cost * rng.uniform(1.0, 1.4, board.shape)
        times, pred = graph.search(cost, target, reverse=True)
        for r, c in starts[rng.integers(0, len(starts), samples)].tolist():
            if not np.isfinite(times[r, c]):
                continue
            path = graph.walk_back(pred, (r, c))
            counts[path[:, 0], path[:, 1]] += 1.0
            step = path[1:] - path[:-1]
            np.add.at(flow_y, (path[:-1, 0], path[:-1, 1]), step[:, 0])
            np.add.at(flow_x, (path[:-1, 0], path[:-1, 1]), step[:, 1])

    score = counts * distance
    score[distance * board.cell_m < keep_out_m] = 0.0
    score[~passable] = 0.0
    return score, flow_y, flow_x
