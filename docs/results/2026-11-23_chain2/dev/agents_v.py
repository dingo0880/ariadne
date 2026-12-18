"""개발용 방법 이름 → 에이전트. 예: greedy, escape_v2_k1, chain_d0_h0.01, chain_d1_h0.03, escape_v3_fs0.5"""
from ariadne_nav.agents.chain_survival import ChainSurvival
from ariadne_nav.agents.chain_survival_v2 import ChainSurvivalV2
from ariadne_nav.agents.escape_count_v3 import EscapeCountV3
from ariadne_nav.agents.escape_count_v4 import EscapeCountV4
from ariadne_nav.eval.runner import make_agent

def build(name, cfg, seed):
    if name.startswith("chain_d") and ("_h" in name or "_fs" in name):
        look = name.startswith("chain_d1")
        h = float(name.split("_h")[1].split("_")[0]) if "_h" in name else 0.0
        fs = float(name.split("_fs")[1]) if "_fs" in name else None
        return ChainSurvivalV2(cfg, lookahead=look, time_loss=h, forward_share=fs)
    if name.startswith("escape_v4"):
        return EscapeCountV4(cfg, float(name.split("_fs")[1]) if "_fs" in name else None)
    if name.startswith("escape_v3_fs"):
        return EscapeCountV3(cfg, float(name.split("_fs")[1]))
    return make_agent(name, cfg, seed)
