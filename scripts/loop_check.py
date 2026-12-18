"""결정적 평가의 시간 초과가 좁은 곳을 맴돈 것인지 본다 (11/20 진단, 검증 판만).

`eval/step5_split.py eval`의 결과(outputs/step5_split/val_episodes.csv)에서 그 방법이 시간 초과로 끝난 판을
같은 저장본으로 다시 돌려 틱마다 위치를 기록한다. 판의 뒤 절반에서 밟은 다른 칸 수가 적으면 맴돈 것으로 본다
(보고서에서는 10칸 이하를 "좁게 맴돎"으로 셌다. 10은 내가 정한 값이다).

  python scripts/loop_check.py ppo@D_final_det outputs/rl/split_D_timeout_seed0/final.zip
"""

from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path

from ariadne_nav.eval.runner import play
from ariadne_nav.eval.step5_diag import _factory, boards
from ariadne_nav.rl.agent import PPOAgent
from ariadne_nav.rl.settings import load_rl_config

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    method, model = sys.argv[1], Path(sys.argv[2])
    with (ROOT / "outputs" / "step5_split" / "val_episodes.csv").open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["method"] == method]
    cfg = load_rl_config("ppo_path_risk")  # 관측 설정만 쓴다 (보상은 결과에 영향이 없다)
    verdicts = {(s, seed): v for s, seed, v in boards(cfg, role="validation")}
    agent = PPOAgent(str(model))
    targets = [r for r in rows if r["outcome"] == "TIMEOUT"]
    print(method, "시간 초과", len(targets), "판")
    for r in targets:
        s, seed = r["scenario"], int(r["seed"])
        pos: list[tuple[int, int]] = []
        episode, _, _ = play(s, "ppo", seed, cfg["overrides"], on_tick=lambda w: pos.append(w.pos), agent=agent,
                             world_factory=_factory(verdicts[(s, seed)]))
        # 평가와 같은 결과가 나와야 한다 (결정적 정책, 같은 판)
        assert episode.outcome.name == "TIMEOUT", (s, seed, episode.outcome)
        half = pos[len(pos) // 2:]
        moves = sum(a != b for a, b in zip(half, half[1:]))
        top = Counter(half).most_common(1)[0][1]
        print(f"{s:10s} {seed} 틱 {len(pos)} 판단 {episode.decisions} | 뒤 절반: 다른 칸 {len(set(half))}개, "
              f"움직인 틱 {moves}/{len(half) - 1}, 가장 오래 있던 칸 {top}틱 | 전체 다른 칸 {len(set(pos))}개")


if __name__ == "__main__":
    main()
