# 비교 기준 고정 (2026-11-24)

사용자 지시 (11/24): "제일 성능 좋은 그리디·체인·이스케이프 3개만 정리해서 프리즈".
이 셋을 앞으로 RL과 비교할 규칙 기반 기준으로 고정한다. 아래 파일은 고치지 않는다.

## 고정한 3개

| 이름 (runner 방법 이름) | 한 줄 설명 | 새 판 1200개 성공률 |
|---|---|---|
| **Greedy** (`greedy`) | 후보 칸 자체의 추정 위험이 가장 낮은 곳, 같으면 목표에 가장 가까운 곳 (가는 길의 위험은 안 봄) | 52.8% (634) |
| **ChainSurvival d1** (`chain_d1`) | 후보까지 + 후보에서 목표까지 살아서 갈 확률이 가장 높은 곳 | 58.9% (707) |
| **EscapeCount v4** (`escape_v4`) | ChainSurvival d1 순위가 같은 후보끼리, 살아남는 다음 선택지 기대 개수가 많은 곳 | 59.9% (719) |

새 판 = 시드 940000~940199, 목표형 6개 시나리오 × 200판. 결과 원본: `docs/results/2026-11-23_chain2/`.

### 시나리오별 성공률

| 시나리오 | Greedy | ChainSurvival d1 | EscapeCount v4 |
|---|---|---|---|
| 화생방 | 49.0% | 58.0% | **61.5%** |
| 후퇴/전진 | **54.0%** | 48.0% | 48.5% |
| 방사능 | 42.5% | 74.5% | **76.0%** |
| 시가전 | 54.0% | 55.5% | **56.0%** |
| CQB | **61.5%** | 59.0% | 60.5% |
| 건물 화재 | 56.0% | **58.5%** | 57.0% |
| **합산** | 52.8% | 58.9% | **59.9%** |

| 지표 (1200판) | Greedy | ChainSurvival d1 | EscapeCount v4 |
|---|---|---|---|
| 막다른 상태에 빠진 비율 | 28.4% | 21.0% | 22.6% |
| 시간 초과 | 0.5% | 2.2% | 2.6% |
| 판단 1번 평균 시간 | 8.2ms | 15.4ms | 60.3ms |

같은 판끼리 비교 (앞쪽만 성공 : 뒤쪽만 성공, 정확 McNemar, 1200판 합산):
- ChainSurvival d1 vs Greedy: 165 : 92, p < 0.001
- EscapeCount v4 vs Greedy: 214 : 129, p < 0.001
- EscapeCount v4 vs ChainSurvival d1: 129 : 117, p = 0.48 (차이 확인 안 됨)

## 왜 이 버전인가

- **Greedy**: 버전이 하나뿐이다.
- **ChainSurvival**: d1과 d0 중 d1. 세 번 잰 값이 모두 d1이 조금 높다 (개발 시드 357 : 353판, 시드 930000번대 59.3% : 57.9%, 940000번대 58.9% : 58.3%). 다만 차이는 어느 때도 뚜렷하지 않다 (940000번대 47 : 40, p = 0.52).
- **EscapeCount**: v4. 같은 판에서 v2보다 많이 산다 (192 : 131, p = 0.0008, 사전 기록 판정 1). 기존 k=1·k=2는 Step 4에서 Greedy보다 낮았고, v3은 개발 시드 둘째 묶음에서 재현되지 않아 최종 평가에 넣지 않았다.
- EscapeCount v4는 ChainSurvival d1을 안에 쓴다. 두 성적이 거의 같은 이유다. "선택지 수만 세는 EscapeCount"가 아니다.

## 고정한 설정값

| 설정 | 값 | 쓰는 곳 |
|---|---|---|
| `action.risk_filter_threshold` | 0.5 | 추정 위험이 이 값 이상인 후보는 환경이 미리 뺀다 (세 방법 모두) |
| `pathing.risk_weight` | 20.0 | 세 방법 모두 길찾기 비용 |
| `escape.forward_share` | 0.5 | EscapeCount v4 전진 필터 |
| `escape.hop_ticks` | 기본 12. 화생방·후퇴/전진·방사능·시가전 48, CQB·건물 화재 16 | EscapeCount v4 선택지 세기 |
| ChainSurvival 칸 손실 | −log(1 − min(위험, 0.999)) | d1, v4 |
| EscapeCount v4 동점 폭 | 1e-5 | v4 |

## 고정한 파일 (sha256 앞 8자리, 전체 값은 `hashes.txt`)

| 파일 | 지문 |
|---|---|
| `ariadne_nav/agents/greedy.py` | `9139f9e7` |
| `ariadne_nav/agents/travel.py` | `72adc604` |
| `ariadne_nav/agents/chain_survival.py` | `8dff292a` |
| `ariadne_nav/agents/escape_count.py` | `f2def451` |
| `ariadne_nav/agents/escape_count_v3.py` | `6406f52d` (v4가 경로 손실 계산 함수를 가져다 씀) |
| `ariadne_nav/agents/escape_count_v4.py` | `4138be43` |
| `ariadne_nav/eval/runner.py` | `95de7027` |
| `ariadne_nav/configs/common.yaml` | `82071653` |
| 시나리오 설정 `cbrn`·`retreat`·`radiation`·`urban`·`cqb`·`fire` `.yaml` | `58411e8a`·`eb34108f`·`0acf1d18`·`e0109fee`·`75fb1f9d`·`8651a7fc` |

- 같은 파일의 복사본을 `src/`에 둔다.
- 엔진 지문은 `b1d023aa…`다 (11/10·11/11·11/20·11/24와 같음).

## 규칙

- 위 파일과 설정값을 고치지 않는다.
- 규칙을 바꾸고 싶으면 새 이름(예: `escape_v5`)과 새 파일로 만들고, 처음 쓰는 시드 범위로 다시 잰다. 고정한 셋은 그대로 둔다.
- 확인 방법: 프로젝트 루트에서 `python docs/results/2026-11-24_freeze/check_freeze.py`
  - 지문을 비교하고, 판 18개(CQB 10, 건물 화재 5, 방사능 3)를 세 방법으로 다시 돌려 저장된 결과와 같은지 본다.
  - 11/24 클라우드 사본에서 실행: 지문 모두 같음, 54판 중 54판 같음 (`check_output.txt`).
  - `--hash-only`를 붙이면 지문만 본다.

## 아직 안 된 것

- 연구실 PC에는 `escape_count_v4.py`, `escape_count_v3.py`와 runner의 `escape_v4` 줄이 아직 없다. PC에 옮기기 전까지 PC 쪽은 고정된 상태가 아니다.
- 시드 940000번대를 PC가 다른 일에 썼는지 확인하지 못했다. 겹치면 이 성적은 다른 시드로 다시 잰다.
