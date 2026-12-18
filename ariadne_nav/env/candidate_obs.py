"""RL용 관측 추가분. 정책이 후보 번호가 아니라 후보의 내용과 내 상태를 보고 고르게 한다.

기본 관측(지도 16채널 + 벡터 8)에는 16개 후보가 어디인지, 내가 지도 어디에 있는지, 걸음이
얼마나 진행됐는지가 없다 (점검 보고서 R01, R02). 그래서 RL용으로만 세 가지를 더한다.

- `cand` (K, F): 후보마다 아래 F개 값. 모두 -1~1. `obs.candidate_path_risk`가 켜지면 경로 위험 2개를 뒤에 붙인다.
- `cand_pos` (K, 2): 후보가 축소 지도(64×64)의 어디인지. 0~1.
- `self` (S,): 내 위치와 걸음 상태 (아래 SELF_FEATURES).

전부 공개 정보다. 비교 기준(Greedy, EscapeCount)이 info로 받는 것과 내 몸 상태만 쓴다:
후보 칸과 마스크, 공개 위험 지도, 지형과 확인한 잔해로 잰 시간(`known_cost`), 공개된 마감,
내 위치·경로·쌓은 이동 여유. "남은 탈출로 수" 같은 규칙의 판단 결과나 숨은 위험은 넣지 않는다.

방향과 거리는 층 안 좌표로 잰다. 건물은 층을 옆으로 이어 붙인 판이라 판 좌표의 차이가
실제 방향이 아니기 때문이다.
"""

from __future__ import annotations

import numpy as np

from ariadne_nav.core.board import Cell, FloorPlan, step_need
from ariadne_nav.core.moves import MoveGraph
from ariadne_nav.core.world import PublicView
from ariadne_nav.env.observation import ReducedGrid

CANDIDATE_FEATURES = (
    "고를 수 있음",
    "목표 칸",
    "거리 (후보 반경의 2배가 1)",
    "목표 쪽 전진 (지금 남은 시간 대비)",
    "가는 시간 (지금 남은 시간의 2배가 1)",
    "추정 위험",
    "층 차이 (위가 +)",
    "시간 여유 (마감 대비)",
    "방향 세로 (아래가 +)",
    "방향 가로 (오른쪽이 +)",
)
NUM_CANDIDATE_FEATURES = len(CANDIDATE_FEATURES)

# obs.candidate_path_risk가 켜지면 cand 뒤에 붙는다 (11/10 진단 뒤 사용자 결정).
# 길은 World.set_subgoal과 같은 비용(알려진 이동 비용 + risk_weight × 추정 위험)으로 짠 최단 경로다.
PATH_RISK_FEATURES = (
    "경로 위 위험 합 (1 - exp(-합 / path_risk_scale), 갈 수 없으면 1)",
    "경로 위 최대 위험 (갈 수 없으면 1)",
)
NUM_PATH_RISK_FEATURES = len(PATH_RISK_FEATURES)

# obs.candidate_recent가 켜지면 경로 위험 뒤에 붙는다 (11/24 사용자 결정, CLAUDE.md 9장).
# 둘 다 내가 지나온 기록이다. 값은 1 - exp(-Σ exp(-(지금 - 그때) / recent_tau_ticks))로 0~1이다.
RECENT_FEATURES = (
    "길 앞쪽 되밟음 (걸을 길의 앞 recent_ahead_cells칸마다 최근 밟은 정도의 평균)",
    "비슷한 후보 고른 정도 (지난 판단에서 축소 지도 한 칸 안의 중간목표를 고른 정도)",
)
NUM_RECENT_FEATURES = len(RECENT_FEATURES)

SELF_FEATURES = (
    "내 위치 세로 (축소 지도, 0~1)",
    "내 위치 가로 (축소 지도, 0~1)",
    "걸음 도중 (1이면 다른 칸으로 틀 때 쌓은 여유를 잃는다)",
    "쌓은 여유 (0~1). 걷는 중이면 다음 칸까지 진행 비율, 도착 직후(경로 없음)면 남은 틱",
    "걷는 방향 세로",
    "걷는 방향 가로",
    "걷는 방향 층 (계단 위가 +)",
)
NUM_SELF_FEATURES = len(SELF_FEATURES)


def local_coords(cells: np.ndarray, floors: FloorPlan | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(층, 층 안 세로, 층 안 가로). 야외·도시는 층이 0이다."""
    cells = np.asarray(cells).reshape(-1, 2)
    if floors is None:
        return np.zeros(len(cells)), cells[:, 0].astype(np.float64), cells[:, 1].astype(np.float64)
    level, r, c = floors.local(cells[:, 0], cells[:, 1])
    return level.astype(np.float64), r.astype(np.float64), c.astype(np.float64)


def candidate_features(
    cells: np.ndarray,
    mask: np.ndarray,
    view: PublicView,
    to_goal: np.ndarray | None,
    travel: np.ndarray,
    gap: np.ndarray,
    reach_cells: float,
    floors: FloorPlan | None,
) -> np.ndarray:
    """(K, F) 특징. cells·mask는 후보 생성기 출력, travel은 내 위치에서 걸리는 틱(공개 지도),
    gap은 내 위치에서 후보까지 거리(칸, 건물은 층 높이 포함)다."""
    k = len(cells)
    rr, cc = cells[:, 0], cells[:, 1]
    out = np.zeros((k, NUM_CANDIDATE_FEATURES), dtype=np.float32)
    out[:, 0] = mask.astype(np.float32)
    if view.goal is not None:
        out[:, 1] = (rr == view.goal[0]) & (cc == view.goal[1])
    out[:, 2] = np.minimum(gap / max(reach_cells, 1.0), 2.0) / 2.0

    took = travel[rr, cc]
    if to_goal is not None and np.isfinite(to_goal[view.pos]) and to_goal[view.pos] > 0:
        here = float(to_goal[view.pos])
        left = to_goal[rr, cc]
        progress = np.where(np.isfinite(left), (here - left) / here, -1.0)
        out[:, 3] = np.clip(progress, -1.0, 1.0)
        out[:, 4] = np.where(np.isfinite(took), np.minimum(took / here, 2.0) / 2.0, 1.0)
        deadline = max(float(view.deadline_ticks), 1.0)
        slack = np.where(np.isfinite(took) & np.isfinite(left), (deadline - took - left) / deadline, -1.0)
        out[:, 7] = np.clip(slack, -1.0, 1.0)
    else:
        out[:, 4] = np.where(np.isfinite(took), 0.0, 1.0)

    out[:, 5] = np.clip(view.risk_map()[rr, cc], 0.0, 1.0)
    level, r, c = local_coords(cells, floors)
    here_level, here_r, here_c = local_coords(np.array([view.pos]), floors)
    if floors is not None and floors.count > 1:
        out[:, 6] = np.clip((level - here_level[0]) / (floors.count - 1), -1.0, 1.0)
    dr, dc = r - here_r[0], c - here_c[0]
    length = np.hypot(dr, dc)
    moving = length > 0
    out[moving, 8] = dr[moving] / length[moving]
    out[moving, 9] = dc[moving] / length[moving]
    return out


def plan_search(
    graph: MoveGraph, known_cost: np.ndarray, risk: np.ndarray, risk_weight: float, start: Cell
) -> tuple[np.ndarray, np.ndarray]:
    """World.set_subgoal과 같은 비용(알려진 이동 비용 + risk_weight × 추정 위험)으로 start에서 한 탐색."""
    cost = known_cost.astype(np.float64)
    if risk_weight > 0.0:
        cost = cost + risk_weight * risk
    return graph.search(cost, start)


def path_risk_raw(
    graph: MoveGraph, known_cost: np.ndarray, risk: np.ndarray, risk_weight: float, start: Cell, cells: np.ndarray,
    search: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """후보마다 실제로 걸을 길의 칸들(출발 칸 빼고 후보 칸까지)의 추정 위험 합과 최댓값.

    plan_path와 같은 비용·같은 탐색이라 길이 World.set_subgoal의 길과 같다. 탐색은 한 번만 하고
    후보마다 이전 칸 표를 되짚는다. 갈 수 없는 후보는 합 inf, 최대 1. 제자리 후보는 0.
    search는 plan_search의 결과다. 주면 다시 찾지 않는다.
    """
    dist, pred = search if search is not None else plan_search(graph, known_cost, risk, risk_weight, start)
    flat = np.asarray(risk, dtype=np.float64).ravel()
    width = graph.width
    here = start[0] * width + start[1]
    k = len(cells)
    sums = np.zeros(k)
    maxs = np.zeros(k)
    for i, (r, c) in enumerate(np.asarray(cells).reshape(-1, 2)):
        r, c = int(r), int(c)
        if (r, c) == start:
            continue
        if not (np.isfinite(known_cost[r, c]) and np.isfinite(dist[r, c])):
            sums[i], maxs[i] = np.inf, 1.0
            continue
        at = r * width + c
        total, top = 0.0, 0.0
        while at != here:
            v = flat[at]
            total += v
            top = max(top, v)
            at = int(pred[at])
        sums[i], maxs[i] = total, top
    return sums, maxs


def path_risk_features(sums: np.ndarray, maxs: np.ndarray, scale: float) -> np.ndarray:
    """(K, 2). 합은 1 - exp(-합 / scale)로 0~1에 넣는다."""
    out = np.empty((len(sums), NUM_PATH_RISK_FEATURES), dtype=np.float32)
    out[:, 0] = np.where(np.isfinite(sums), 1.0 - np.exp(-np.asarray(sums) / max(scale, 1e-9)), 1.0)
    out[:, 1] = np.clip(maxs, 0.0, 1.0)
    return out


def visit_trace(visits: list[tuple[int, int]], t: int, tau: float, size: int) -> np.ndarray:
    """칸마다 Σ exp(-(t - 그 칸에 들어간 틱) / tau). visits는 (틱, 평탄한 칸 번호) 목록이고 출발 칸도 들어 있다."""
    if not visits:
        return np.zeros(size)
    when = np.array([v[0] for v in visits], dtype=np.float64)
    where = np.array([v[1] for v in visits], dtype=np.int64)
    return np.bincount(where, weights=np.exp(-(t - when) / tau), minlength=size)


def walked_ahead(
    search: tuple[np.ndarray, np.ndarray], known_cost: np.ndarray, start: Cell, cells: np.ndarray,
    trace: np.ndarray, ahead: int,
) -> np.ndarray:
    """(K,) 후보마다 걸을 길의 앞 ahead칸의 1 - exp(-trace) 평균. trace는 visit_trace (평탄한 배열).

    길은 path_risk_raw와 같은 탐색의 이전 칸 표로 되짚는다. 제자리 후보는 지금 칸의 값, 갈 수 없는 후보는 0.
    """
    dist, pred = search
    width = known_cost.shape[1]
    here = start[0] * width + start[1]
    seen = 1.0 - np.exp(-np.asarray(trace, dtype=np.float64))
    out = np.zeros(len(cells))
    for i, (r, c) in enumerate(np.asarray(cells).reshape(-1, 2)):
        r, c = int(r), int(c)
        if (r, c) == start:
            out[i] = seen[here]
            continue
        if not (np.isfinite(known_cost[r, c]) and np.isfinite(dist[r, c])):
            continue
        back = []
        at = r * width + c
        while at != here:
            back.append(at)
            at = int(pred[at])
        first = back[::-1][:ahead]
        out[i] = float(seen[first].mean())
    return out


def chosen_near(
    choices: list[tuple[int, Cell]], t: int, tau: float, cells: np.ndarray, radius: float, gap,
) -> np.ndarray:
    """(K,) 1 - exp(-Σ exp(-(t - 고른 틱) / tau)). 합은 후보에서 radius칸 안에 있던 지난 중간목표만 더한다.

    gap(rows, cols, cell)은 후보 범위와 같은 거리 함수다 (건물은 층 안 거리와 층 높이).
    """
    cells = np.asarray(cells).reshape(-1, 2)
    total = np.zeros(len(cells))
    for when, cell in choices:
        near = gap(cells[:, 0], cells[:, 1], cell) <= radius
        total += np.exp(-(t - when) / tau) * near
    return 1.0 - np.exp(-total)


def candidate_positions(cells: np.ndarray, grid: ReducedGrid) -> np.ndarray:
    """칸이 축소 지도에서 놓인 자리의 가운데. 0~1로 나타낸다."""
    reduced = np.asarray(cells).reshape(-1, 2) // grid.block
    return ((reduced + 0.5) / grid.size).astype(np.float32)


def self_features(
    pos: Cell, path: list[Cell], budget: float, move_cost: np.ndarray, grid: ReducedGrid, floors: FloorPlan | None
) -> np.ndarray:
    """내 위치와 걸음 상태. World의 이동 규칙(set_path, _move_agent)을 그대로 옮겼다.

    budget은 매 틱 1씩 쌓이고, 다음 칸의 이동 비용만큼 모이면 그 칸으로 옮긴다. 1 이상
    쌓인 채로 다른 칸으로 틀거나 서면 쌓은 것을 잃는다.
    """
    out = np.zeros(NUM_SELF_FEATURES, dtype=np.float32)
    out[0:2] = candidate_positions(np.array([pos]), grid)[0]
    out[2] = float(budget >= 1.0)
    if path:
        nxt = path[0]
        need = float(step_need(move_cost[nxt], nxt[0] != pos[0] and nxt[1] != pos[1]))
        out[3] = min(budget / need, 1.0) if np.isfinite(need) and need > 0 else 0.0
        level, r, c = local_coords(np.array([nxt, pos]), floors)
        out[4] = np.sign(r[0] - r[1])
        out[5] = np.sign(c[0] - c[1])
        out[6] = np.sign(level[0] - level[1])
    else:
        # 중간목표에 막 도착하면 경로는 비지만 1틱이 안 되는 여유가 남고, 다음 걸음에 어느 방향이든 쓰인다
        # (World.set_path). 숨기면 다음 이동이 다른 두 상태가 같아 보인다 (11/7 Codex 지적).
        out[3] = min(max(budget, 0.0), 1.0)
    return out
