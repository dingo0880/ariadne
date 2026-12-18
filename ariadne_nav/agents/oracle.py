"""신(Oracle). 숨은 위협의 위치와 같은 시드의 위험 전개를 모두 안다.

점수 상한, 판 검사, 막다른 상태 판정에만 쓴다. 에이전트 관측에는 절대 넣지 않는다.
"""

from __future__ import annotations

from typing import Any

from ariadne_nav.core.solver import DIRS, Plan, Solver, State
from ariadne_nav.core.world import World

__all__ = ["DIRS", "Oracle", "Plan", "State", "play_plan"]


class Oracle(Solver):
    def __init__(self, cfg: dict[str, Any], seed: int, hidden_seed: int | None = None):
        world = World(cfg, seed, hidden_seed)
        super().__init__(world.board, world.zone, world.layers, world.max_ticks, world.mode, world.goal, world.graph)
        self.start = State(0, world.pos, world.hp, 0.0)
        self.world_board = world.board

    def solvable(self, state: State | None = None) -> bool:
        return super().solvable(state or self.start)

    def plan(self, state: State | None = None) -> Plan | None:
        return super().plan(state or self.start)


def play_plan(world: World, plan: Plan) -> None:
    """계획을 World에서 그대로 실행한다."""
    while not world.done:
        target = plan.moves.get(world.t)
        world.set_path([target] if target is not None else [])
        world.tick()
