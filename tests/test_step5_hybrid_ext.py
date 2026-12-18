"""섞기 확장 (11/29): 방법 순서, 이름, 새 판 범위 예약, 넘겨받는 규칙이 판단 사이에 기억이 없는지."""

import pytest

from ariadne_nav.config import load_config
from ariadne_nav.env.ariadne_env import AriadneEnv
from ariadne_nav.eval import step5_hybrid_ext as ext
from ariadne_nav.eval.runner import make_agent
from ariadne_nav.eval.seeds import HYBRID_EXT_SEEDS, V2_SEEDS, check_dev_seeds, overlaps


def test_methods_order_and_names():
    names = [m for m, _, _ in ext.methods()]
    assert len(names) == len(set(names)) == 3 + 4 * len(ext.SEEDS)
    for s in ext.SEEDS:
        pure = names.index(f"ppo@B3m_s{s}_final_det")
        for f in ext.FALLBACKS:
            assert names.index(ext.hyb_name(s, f)) > pure  # 재현 확인에 순수 PPO 기록이 먼저 필요하다


def test_new_range_is_reserved():
    assert not overlaps(HYBRID_EXT_SEEDS, V2_SEEDS)
    cfg = load_config("retreat")
    with pytest.raises(ValueError):
        check_dev_seeds([920000], cfg)


@pytest.mark.parametrize("method", ["chain_d1", "escape_v4"])
def test_fallback_has_no_memory(method):
    """판 중간에 넘겨받아도 처음부터 쓴 것과 같게 고른다: 앞선 판단을 본 규칙과 새 규칙의 선택이 같다."""
    env = AriadneEnv("retreat")
    obs, info = env.reset(seed=3)
    cfg = load_config("retreat")
    used = make_agent(method, cfg, 3)
    for _ in range(3):
        a = used.act(obs, info)
        obs, _, done, _, info = env.step(a)
        assert not done
    fresh = make_agent(method, cfg, 3)
    assert used.act(obs, info) == fresh.act(obs, info)
