import sys, time
sys.path.insert(0, sys.argv[1])
from agents_v import build
from ariadne_nav.eval.runner import play
from ariadne_nav.config import load_config
bad = 0
for scen, seeds in (("cqb", range(100, 104)), ("radiation", range(100, 102)), ("fire", range(100, 103))):
    cfg = load_config(scen)
    for s in seeds:
        for look in (0, 1):
            a, *_ = play(scen, f"chain_d{look}", s)
            b, *_ = play(scen, "x", s, agent=build(f"chain_d{look}_h0", cfg, s))
            same = (a.outcome, a.ticks, a.decisions) == (b.outcome, b.ticks, b.decisions)
            bad += not same
            print(scen, s, look, a.outcome.name, a.ticks, b.outcome.name, b.ticks, "OK" if same else "DIFF", flush=True)
print("mismatches", bad)
for scen in ("cqb", "fire", "radiation", "urban", "retreat", "cbrn"):
    cfg = load_config(scen); t = time.time()
    e, *_ = play(scen, "v3", 100, agent=build("escape_v3_fs0.5", cfg, 100))
    print("v3", scen, e.outcome.name, e.ticks, e.decisions, f"{e.decide_ms:.0f}ms/decision", f"{time.time()-t:.0f}s", flush=True)
