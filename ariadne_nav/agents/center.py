"""Center. 다음 안전구역 한가운데에 가장 가까운 후보로 간다.

앞을 전혀 세지 않는 단순한 규칙이다. EscapeCount의 이득이 판단 덕분인지, 원 가운데로
가서 시간을 번 덕분인지 가르는 진단에 쓴다.
"""

from __future__ import annotations

from typing import Any

import numpy as np


class Center:
    def __init__(self, cfg: dict[str, Any]):
        pass

    def act(self, obs: dict[str, np.ndarray], info: dict[str, Any]) -> int:
        view = info["view"]
        cells = info["candidates"]
        allowed = np.flatnonzero(info["action_mask"])
        rows, cols = np.nonzero(view.safe_next)
        distance = np.hypot(cells[allowed, 0] - rows.mean(), cells[allowed, 1] - cols.mean())
        return int(allowed[distance.argmin()])
