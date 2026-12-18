"""B 300만 판단 이어 학습 평가 (eval/step5_long.py, 11/27)의 고르기·짝짓기·판정."""

from ariadne_nav.eval.step5_long import compare_methods, judge, pair, pick_best


def _row(method, steps, point, outcome, scenario="radiation", seed="1"):
    return {"method": method, "steps": str(steps), "point": point, "model": f"{method}.zip", "outcome": outcome,
            "scenario": scenario, "seed": seed}


def test_pick_best_prefers_success_then_fewer_deaths_then_earlier():
    rows = [_row("a", 500, "ppo_500_steps", "SUCCESS"), _row("a", 500, "ppo_500_steps", "DEAD_HAZARD"),
            _row("b", 900, "ppo_900_steps", "SUCCESS"), _row("b", 900, "ppo_900_steps", "TIMEOUT"),
            _row("c", 700, "ppo_700_steps", "SUCCESS"), _row("c", 700, "ppo_700_steps", "TIMEOUT"),
            _row("d", 300, "ppo_300_steps", "DEAD_LETHAL"), _row("d", 300, "ppo_300_steps", "DEAD_LETHAL")]
    best = pick_best(rows)
    assert best["method"] == "c"  # 성공 1개로 같고, 사망 0인 b·c 중 판단 수가 작은 c


def test_pair_counts_gains_and_losses():
    old = {("radiation", "1"): {"outcome": "DEAD_HAZARD"}, ("radiation", "2"): {"outcome": "SUCCESS"},
           ("cqb", "3"): {"outcome": "TIMEOUT"}}
    new = {("radiation", "1"): {"outcome": "SUCCESS"}, ("radiation", "2"): {"outcome": "TIMEOUT"},
           ("cqb", "3"): {"outcome": "SUCCESS"}}
    st = pair(new, old)
    assert (st["얻은 성공"], st["잃은 성공"]) == (2, 1)
    assert (st["old_성공"], st["new_성공"], st["old_사망"], st["new_사망"]) == (1, 2, 1, 0)


def test_judge_rule():
    st = lambda o_s, n_s, o_d, n_d: {"old_성공": o_s, "new_성공": n_s, "old_사망": o_d, "new_사망": n_d}  # noqa: E731
    assert judge({0: st(140, 150, 133, 120), 1: st(140, 145, 120, 120), 2: st(109, 100, 116, 130)},
                 st(389, 395, 369, 370))["판정"] == "채택 기준을 통과하지 못했다"
    assert judge({0: st(140, 150, 133, 120), 1: st(140, 145, 120, 120), 2: st(109, 100, 116, 120)},
                 st(389, 395, 369, 360))["판정"] == "채택 기준을 통과했다"
    assert judge({0: st(140, 160, 133, 120), 1: st(140, 139, 120, 120), 2: st(109, 100, 116, 115)},
                 st(389, 399, 369, 355))["판정"].startswith("합에서는 통과")


def test_segments_join_and_drop_abandoned_checkpoints(tmp_path, monkeypatch):
    """끊긴 학습을 _part2로 이으면, 이어 받은 시점 뒤의 첫 구간 저장본은 빼고 두 구간을 합친다 (11/28)."""
    import json

    import ariadne_nav.eval.step5_long as m

    first = tmp_path / "split_B_3m_seed1"
    second = tmp_path / "split_B_3m_seed1_part2"
    for d in (first / "checkpoints", second / "checkpoints"):
        d.mkdir(parents=True)
    for n in (50, 100, 150):
        (first / "checkpoints" / f"ppo_{n}_steps.zip").write_bytes(b"x")
    (first / "run.json").write_text(json.dumps({"status": "failed", "done_steps": 160}), encoding="utf-8")
    (second / "checkpoints" / "ppo_200_steps.zip").write_bytes(b"x")
    (tmp_path / "split_B_3m_seed1_part2.log").write_text("로그", encoding="utf-8")  # 같은 이름의 로그 파일은 구간이 아니다
    (second / "final.zip").write_bytes(b"x")
    (second / "run.json").write_text(json.dumps({"status": "complete", "done_steps": 300, "resume": {"num_timesteps": 100}}),
                                     encoding="utf-8")
    monkeypatch.setattr(m, "RUNS", tmp_path)
    assert [p.name for p in m.segments(1)] == ["split_B_3m_seed1", "split_B_3m_seed1_part2"]
    items = m.checkpoint_items(1)
    assert [(n, s) for n, s, _ in items] == [("ppo_50_steps", 50), ("ppo_100_steps", 100), ("ppo_200_steps", 200), ("final", 300)]
    assert m.final_path(1) == second / "final.zip"


def test_compare_methods_cover_all_arms():
    names = [m for m, _ in compare_methods()]
    assert names[0] == "greedy" and len(names) == 1 + 3 * 3
    assert {"ppo@B40_s2_det", "ppo@B3m_s2_final_det", "ppo@B3m_s2_best_det"} <= set(names)
