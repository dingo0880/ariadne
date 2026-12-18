# 자취방 PC 확인 (2026-11-09)

자취방 PC(Ryzen 7 7800X3D, RTX 4070 SUPER, Windows 11 26200)에서 연구실 커밋 `cb819ee`와 같은 코드로 확인했다.
가상환경은 Python 3.13.13이고 패키지 37개가 연구실 PC와 버전까지 같다 (`constraints-lab.txt`). torch 2.11.0+cu128에서 CUDA를 쓸 수 있다.
엔진 지문(`engine_hash`)은 `b1d023aadb0604ed551db57ef8e4f1098b63a8fde6215328549589df3b02d5e4`로 판 캐시와 같다.

## 1. 전체 테스트

`pytest -q --no-header -p no:cacheprovider -rs tests`: **630개 통과**, 건너뛴 것 없음, 163초.
칸 순서가 같은 값으로 갈리는 후퇴/전진 판 3개(900117, 900120, 900182)의 지형 해시 테스트(`tests/test_board_ties.py`)도 통과했다.

## 2. 판과 결과가 연구실·클라우드와 같은가

연구실의 판 지문 파일(`board_fingerprint_*_win.json`)은 넘어오지 않았다. 대신 `docs/results`의 Step 4 결과 파일에 있는 판을 이 PC에서 다시 돌려 줄마다 비교했다 (`scripts/result_recheck.py`).
판의 지형·위험·출발지가 하나라도 다르면 에피소드 결과가 달라지므로, 지문보다 넓게 본다.

- 판: 시나리오 6개 × 평가 시드 900000~900019 (20판)
- 방법: Random, Greedy
- 비교: 끝 이유, 틱, 체력(저장값이 소수 한 자리라 ±0.05), 판단 수, 죽인 원인, 지뢰가 지도에 있었는지. 판단 시간은 보지 않는다.
- 비교한 원본: 후퇴/전진·화생방·시가전·방사능은 클라우드(Linux) 결과, CQB·건물 화재는 연구실 PC(Windows) 결과다.

| 시나리오 | 결과 파일 | 판 | 다름 | 걸린 시간 |
|---|---|---|---|---|
| 후퇴/전진 | `2026-11-05_step4_retreat_results.csv` | 40 | 0 | 27초 |
| 화생방 | `2026-11-06_step4_cbrn_results.csv` | 40 | 0 | 32초 |
| 시가전 | `2026-11-07_step4_urban_results.csv` | 40 | 0 | 20초 |
| 방사능 | `2026-11-07_step4_radiation_results.csv` | 40 | 0 | 17초 |
| CQB | `2026-11-07_step4_cqb_results.csv` | 40 | 0 | 4초 |
| 건물 화재 | `2026-11-07_step4_fire_results.csv` | 40 | 0 | 9초 |
| **합계** | | **240** | **0** | 111초 (프로세스 8개) |

## 3. 판 캐시 verify

`python -m ariadne_nav.rl.board_cache verify --role train --count 20`: 학습 시나리오 3개(후퇴/전진, 방사능, CQB)에서 학습 판 20개씩, 이 PC에서 진짜 탐색으로 만든 판과 캐시(연구실 PC에서 만든 출발지 판정)로 재생한 판이 **모두 같다**. 62초.

## 결론

이 PC의 판과 에피소드 결과는 연구실 PC·클라우드와 같다. 연구실에서 만든 판 캐시를 그대로 학습에 쓸 수 있다.

로그 원본(git에 안 들어감): `outputs/pc_home_pytest.txt`, `outputs/pc_home_recheck.txt`, `outputs/pc_home_cache_verify.txt`.
