"""진단: 어려움이 지뢰에서 오는지 시간에서 오는지 잰다. 개발 시드만 쓴다.

실행: python scripts/easy_check.py
"""
from scipy.stats import binomtest
from ariadne_nav.agents.center import Center
from ariadne_nav.config import load_config
from ariadne_nav.core.world import Outcome
from ariadne_nav.eval import runner
from ariadne_nav.eval.seeds import check_dev_seeds

base_make = runner.make_agent
def make(method, cfg, seed):
    return Center(cfg) if method == 'center' else base_make(method, cfg, seed)
runner.make_agent = make

SEEDS = range(3000, 3200)
METHODS = ('greedy', 'escape_k2', 'center', 'oracle')

def hazard(count):
    h = dict(load_config('debug_chain')['hazards'][0]); h['count_per_km2'] = count
    return [h]

def relaxed(count):
    return {'hazards': hazard(count), 'max_ticks': 54,
            'zone': {'wait_ticks': 9, 'shrink_ticks': 9, 'outside_damage': [5.0, 8.0, 12.0]}}

BOARDS = [
    ('지금 판', None),
    ('지금 판, 지뢰 없음', {'hazards': hazard(0.0)}),
    ('시간 여유, 지뢰 26개', relaxed(250.0)),
    ('시간 여유, 지뢰 36개', relaxed(350.0)),
    ('시간 여유, 지뢰 46개', relaxed(450.0)),
]

if __name__ == '__main__':
    check_dev_seeds(SEEDS, load_config('debug_chain'))
    for name, over in BOARDS:
        eps = runner.evaluate('debug_chain', METHODS, SEEDS, over, workers=2, judge=True)
        g = {}
        for e in eps: g.setdefault(e.method, {})[e.seed] = e
        print('##', name, flush=True)
        for m in METHODS:
            v = list(g[m].values()); n = len(v)
            print(f'  {m:10s} 성공 {sum(e.success for e in v)/n:6.1%}  지뢰 {sum(e.outcome is Outcome.DEAD_INSTANT for e in v)/n:6.1%}  원밖사망 {sum(e.outcome is Outcome.DEAD_ZONE for e in v)/n:6.1%}  원밖끝 {sum(e.outcome is Outcome.ENDED_OUTSIDE for e in v)/n:6.1%}  막다른 {sum(e.dead_end for e in v)/n:6.1%}', flush=True)
        for a, b in (('escape_k2','greedy'), ('escape_k2','center')):
            w = sum(g[a][s].success and not g[b][s].success for s in SEEDS); l = sum(g[b][s].success and not g[a][s].success for s in SEEDS)
            p = binomtest(w, w+l, .5).pvalue if w+l else 1.0
            print(f'  {a} vs {b}: {w} : {l}, p={p:.3f}', flush=True)
