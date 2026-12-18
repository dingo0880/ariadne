"""EscapeCount v4와 동일한 후보 순위, 이길 수 있는 후보만 후속 탐색."""

from __future__ import annotations

import numpy as np

from ariadne_nav.agents.escape_count_v4 import TIE, EscapeCountV4


class EscapeCountV4Fast(EscapeCountV4):
    def act(self, obs, info) -> int:
        scores = self.chain.scores(info)
        allowed = scores["allowed"]
        arrive, left = scores["arrive"], scores["left"]
        view = info["view"]
        late = ~np.isfinite(arrive) | (arrive + left > view.deadline_ticks)
        if late.all():
            return int(allowed[np.nan_to_num(arrive + left, nan=np.inf, posinf=1e18).argmin()])

        total = scores["to_cand"] + scores["after"]
        total = np.where(np.isfinite(total), total, 1e18)
        best_total = float(total[~late].min())
        eligible = ~late & (total <= best_total + TIE)
        cells = info["candidates"][allowed]
        if self.forward_share is not None:
            ring = ~late & ~np.all(cells == np.array(view.goal), axis=1)
            if ring.any():
                to_goal = info["to_goal"]
                gain = to_goal[view.pos] - to_goal[cells[:, 0], cells[:, 1]]
                back = gain < self.forward_share * float(gain[ring].max())
                forward = eligible & ~back
                if forward.any():
                    eligible = forward

        remaining = np.flatnonzero(eligible)
        if len(remaining) == 1:
            return int(allowed[remaining[0]])
        options = self.expected_options(info, cells, scores["to_cand"], arrive, eligible)
        keys = (
            np.nan_to_num(arrive[remaining], posinf=1e18),
            np.nan_to_num(left[remaining], posinf=1e18),
            -options[remaining],
        )
        return int(allowed[remaining[np.lexsort(keys)[0]]])
