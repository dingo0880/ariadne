"""체력 변화 입력 실험 H의 요약·판정 (eval/step5_hp_change.py, 11/26)."""

from ariadne_nav.eval.step5_hp_change import SEEDS, judge, map_bootstrap, methods, pair_stats


def test_methods_point_to_final_models():
    items = methods()
    assert [m["seed"] for m in items] == list(SEEDS)
    for m in items:
        assert m["model"].name == "final.zip" and m["model"].parent.name == f"split_H_hpchange_seed{m['seed']}"


def test_pair_stats_counts_gains_losses_and_highlights():
    pairs = [("사망", "성공"), ("사망", "성공"), ("성공", "시간 초과"), ("성공", "사망"), ("시간 초과", "성공"), ("성공", "성공")]
    st = pair_stats(pairs)
    assert st["얻은 성공"] == 3 and st["잃은 성공"] == 2 and st["순이득"] == 1
    assert st["B 사망 → H 도착"] == 2 and st["B 도착 → H 시간 초과"] == 1
    assert st["B_성공"] == 3 and st["H_성공"] == 4 and st["d_사망"] == -1


def _st(b_s, h_s, b_d, h_d):
    return {"B_성공": b_s, "H_성공": h_s, "B_사망": b_d, "H_사망": h_d}


def test_judge_follows_the_rule():
    good = {0: _st(140, 145, 133, 130), 1: _st(140, 142, 120, 120), 2: _st(109, 105, 116, 118)}
    assert judge(good, _st(389, 392, 369, 368))["판정"] == "채택 기준을 통과했다"
    one = {0: _st(140, 150, 133, 130), 1: _st(140, 139, 120, 120), 2: _st(109, 105, 116, 118)}
    assert judge(one, _st(389, 394, 369, 368))["판정"].startswith("합에서는 통과")
    deaths = {0: _st(140, 150, 133, 140), 1: _st(140, 142, 120, 125), 2: _st(109, 112, 116, 118)}
    assert judge(deaths, _st(389, 404, 369, 383))["판정"] == "채택 기준을 통과하지 못했다"


def test_map_bootstrap_is_fixed_and_centered():
    diffs = {i: (1.0 if i < 10 else 0.0) for i in range(100)}
    a = map_bootstrap(diffs, reps=2000)
    assert a == map_bootstrap(diffs, reps=2000)
    assert abs(a[0] - 0.1) < 1e-12 and a[1] < 0.1 < a[2]
