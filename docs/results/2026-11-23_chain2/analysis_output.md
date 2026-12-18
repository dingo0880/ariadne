## 새 시드 940000~940199

| 시나리오 | 방법 | 판 | 성공 | 시간 초과 | 막다른 상태 |
|---|---|---|---|---|---|
| cbrn | greedy | 200 | 98 (49.0%) | 0.0% | 27.5% |
| cbrn | escape_v2_k1 | 200 | 106 (53.0%) | 0.0% | 25.5% |
| cbrn | escape_v4 | 200 | 123 (61.5%) | 3.0% | 17.0% |
| cbrn | chain_d0 | 200 | 118 (59.0%) | 3.0% | 13.5% |
| cbrn | chain_d1 | 200 | 116 (58.0%) | 3.0% | 14.0% |
| retreat | greedy | 200 | 108 (54.0%) | 1.0% | 19.5% |
| retreat | escape_v2_k1 | 200 | 115 (57.5%) | 0.5% | 23.0% |
| retreat | escape_v4 | 200 | 97 (48.5%) | 3.0% | 25.0% |
| retreat | chain_d0 | 200 | 91 (45.5%) | 4.0% | 23.5% |
| retreat | chain_d1 | 200 | 96 (48.0%) | 2.0% | 23.0% |
| radiation | greedy | 200 | 85 (42.5%) | 0.0% | 56.0% |
| radiation | escape_v2_k1 | 200 | 101 (50.5%) | 1.5% | 49.5% |
| radiation | escape_v4 | 200 | 152 (76.0%) | 3.0% | 23.5% |
| radiation | chain_d0 | 200 | 150 (75.0%) | 2.0% | 24.5% |
| radiation | chain_d1 | 200 | 149 (74.5%) | 3.0% | 25.5% |
| urban | greedy | 200 | 108 (54.0%) | 0.0% | 5.5% |
| urban | escape_v2_k1 | 200 | 112 (56.0%) | 0.5% | 6.0% |
| urban | escape_v4 | 200 | 112 (56.0%) | 0.0% | 9.0% |
| urban | chain_d0 | 200 | 111 (55.5%) | 1.0% | 6.0% |
| urban | chain_d1 | 200 | 111 (55.5%) | 0.5% | 5.5% |
| cqb | greedy | 200 | 123 (61.5%) | 2.0% | 20.5% |
| cqb | escape_v2_k1 | 200 | 114 (57.0%) | 6.0% | 24.5% |
| cqb | escape_v4 | 200 | 121 (60.5%) | 6.5% | 21.0% |
| cqb | chain_d0 | 200 | 118 (59.0%) | 6.5% | 22.0% |
| cqb | chain_d1 | 200 | 118 (59.0%) | 5.0% | 19.5% |
| fire | greedy | 200 | 112 (56.0%) | 0.0% | 41.5% |
| fire | escape_v2_k1 | 200 | 110 (55.0%) | 0.0% | 41.5% |
| fire | escape_v4 | 200 | 114 (57.0%) | 0.0% | 40.0% |
| fire | chain_d0 | 200 | 112 (56.0%) | 0.0% | 41.0% |
| fire | chain_d1 | 200 | 117 (58.5%) | 0.0% | 38.5% |
| 합산 | greedy | 1200 | 634 (52.8%) | 0.5% | 28.4% |
| 합산 | escape_v2_k1 | 1200 | 658 (54.8%) | 1.4% | 28.3% |
| 합산 | escape_v4 | 1200 | 719 (59.9%) | 2.6% | 22.6% |
| 합산 | chain_d0 | 1200 | 700 (58.3%) | 2.8% | 21.8% |
| 합산 | chain_d1 | 1200 | 707 (58.9%) | 2.2% | 21.0% |

| 비교 | 범위 | 앞쪽만 성공 | 뒤쪽만 성공 | 차이 | p (정확 McNemar) |
|---|---|---|---|---|---|
| escape_v4 vs escape_v2_k1 | 합산 | 192 | 131 | +5.1%p | 0.000816 |
| escape_v4 vs escape_v2_k1 | cbrn | 50 | 33 | +8.5%p | 0.0784 |
| escape_v4 vs escape_v2_k1 | retreat | 23 | 41 | -9.0%p | 0.0328 |
| escape_v4 vs escape_v2_k1 | radiation | 66 | 15 | +25.5%p | 8.63e-09 |
| escape_v4 vs escape_v2_k1 | urban | 34 | 34 | +0.0%p | 1 |
| escape_v4 vs escape_v2_k1 | cqb | 13 | 6 | +3.5%p | 0.167 |
| escape_v4 vs escape_v2_k1 | fire | 6 | 2 | +2.0%p | 0.289 |
| chain_d1 vs chain_d0 | 합산 | 47 | 40 | +0.6%p | 0.52 |
| chain_d1 vs chain_d0 | cbrn | 9 | 11 | -1.0%p | 0.824 |
| chain_d1 vs chain_d0 | retreat | 12 | 7 | +2.5%p | 0.359 |
| chain_d1 vs chain_d0 | radiation | 9 | 10 | -0.5%p | 1 |
| chain_d1 vs chain_d0 | urban | 4 | 4 | +0.0%p | 1 |
| chain_d1 vs chain_d0 | cqb | 8 | 8 | +0.0%p | 1 |
| chain_d1 vs chain_d0 | fire | 5 | 0 | +2.5%p | 0.0625 |
| escape_v4 vs greedy | 합산 | 214 | 129 | +7.1%p | 5.17e-06 |
| escape_v4 vs greedy | cbrn | 53 | 28 | +12.5%p | 0.00728 |
| escape_v4 vs greedy | retreat | 35 | 46 | -5.5%p | 0.266 |
| escape_v4 vs greedy | radiation | 77 | 10 | +33.5%p | 5.92e-14 |
| escape_v4 vs greedy | urban | 35 | 31 | +2.0%p | 0.712 |
| escape_v4 vs greedy | cqb | 9 | 11 | -1.0%p | 0.824 |
| escape_v4 vs greedy | fire | 5 | 3 | +1.0%p | 0.727 |
| chain_d1 vs greedy | 합산 | 165 | 92 | +6.1%p | 6.18e-06 |
| chain_d1 vs greedy | cbrn | 38 | 20 | +9.0%p | 0.0247 |
| chain_d1 vs greedy | retreat | 26 | 38 | -6.0%p | 0.169 |
| chain_d1 vs greedy | radiation | 68 | 4 | +32.0%p | 4.62e-16 |
| chain_d1 vs greedy | urban | 22 | 19 | +1.5%p | 0.755 |
| chain_d1 vs greedy | cqb | 5 | 10 | -2.5%p | 0.302 |
| chain_d1 vs greedy | fire | 6 | 1 | +2.5%p | 0.125 |
| chain_d0 vs greedy | 합산 | 162 | 96 | +5.5%p | 4.76e-05 |
| chain_d0 vs greedy | cbrn | 39 | 19 | +10.0%p | 0.0119 |
| chain_d0 vs greedy | retreat | 22 | 39 | -8.5%p | 0.0396 |
| chain_d0 vs greedy | radiation | 67 | 2 | +32.5%p | 8.19e-18 |
| chain_d0 vs greedy | urban | 22 | 19 | +1.5%p | 0.755 |
| chain_d0 vs greedy | cqb | 8 | 13 | -2.5%p | 0.383 |
| chain_d0 vs greedy | fire | 4 | 4 | +0.0%p | 1 |
| escape_v4 vs chain_d1 | 합산 | 129 | 117 | +1.0%p | 0.483 |
| escape_v4 vs chain_d1 | cbrn | 38 | 31 | +3.5%p | 0.47 |
| escape_v4 vs chain_d1 | retreat | 35 | 34 | +0.5%p | 1 |
| escape_v4 vs chain_d1 | radiation | 17 | 14 | +1.5%p | 0.72 |
| escape_v4 vs chain_d1 | urban | 33 | 32 | +0.5%p | 1 |
| escape_v4 vs chain_d1 | cqb | 6 | 3 | +1.5%p | 0.508 |
| escape_v4 vs chain_d1 | fire | 0 | 3 | -1.5%p | 0.25 |

보조 — chain_d1 vs chain_d0, 930000번대 + 940000번대 (2400판): 98 : 74, p = 0.0792
