# Ariadne — 숨은 위협을 피하는 연쇄 안전지대 탐색

군사·재난 상황에서 숨은 위협(지뢰, 매복 적, 드론, 보이지 않는 오염 등)을 피해 목표까지 살아서 가는 길을 고르는 시뮬레이션 엔진과 실험 코드다.
"지금 안전한 곳"이 아니라 "이동한 뒤에도 다음 선택지가 남는 곳"을 고르는 판단이 도움이 되는지, 그리고 위험을 공통 속성으로 표현해 배운 판단이 처음 보는 시나리오에도 통하는지 검증한다.

![후퇴/전진 판](docs/results/2026-11-30_scenario_retreat.gif)

*후퇴/전진 판에서 에이전트가 목표(별)로 가는 모습. 숨은 위협까지 모두 보이는 신(oracle) 보기다.*

- 패키지 이름은 `ariadne_nav`다 (PyPI의 GraphQL 라이브러리 `ariadne`와 겹치지 않게).
- 설계 기준 문서는 [CLAUDE.md](CLAUDE.md), 모든 결정·결과·실수 기록은 [PROGRESS.md](PROGRESS.md), 결과 원본은 [docs/results/](docs/results/)에 있다.
- 모든 수치(칸 크기, 거리, 위험 세기)는 실험용 가정값이다. 같은 엔진 안의 결과이지 현장 검증이 아니다.

## 주요 결과

모두 같은 판끼리 짝지은 비교이고, 괄호는 판 단위 재표집 95% 구간이다.

| 질문 | 결과 | 원본 |
|---|---|---|
| 앞을 보는 규칙이 나은가 (H1) | 일반 판 2,400판에서 목표까지 보는 규칙(d1)과 안 보는 규칙(d0)의 차이는 +1.0%p [−0.1, +2.1]로, 효과가 있어도 2.1%p 이하다. 앞길 위험을 미리 아는 판에서는 86.5% 대 52.0%, +34.5%p [+28.0, +41.0]로 확인된다. | `2026-11-29_h1_bound.md`, `2026-11-30_h1_condition.md` |
| 규칙 비교 기준 (6시나리오 1,200판) | Greedy 52.8%, ChainSurvival d1 58.9%, EscapeCount v4 59.9%. 세 규칙은 고정했다. | `2026-11-24_freeze/FREEZE.md` |
| PPO (300만 판단) | 검증 판에서는 Greedy와 같았고 (447 : 447), 새 판에서는 Greedy보다 −7.9%p [−11.6, −4.3] 낮다. 사망은 적고 시간 초과가 많다. | `2026-11-28_b3m.md`, `2026-11-29_hybrid_confirm.md` |
| 처음 보는 시나리오 | 40만 판단 PPO가 Greedy보다 −7.9%p [−11.1, −4.9] 낮다. 학습한 시나리오에서도 −9.5%p라서, 처음 본 조합 때문에 더 떨어진다는 신호는 없다. | `2026-11-27_generalize.md` |
| PUBG 실제 경기 판 (200판) | 300만 판단 PPO가 Greedy보다 −10.7%p [−15.3, −5.8] 낮다. | `2026-11-29_pubg_goal.md` |
| PPO + 규칙 섞기 | 학습 시나리오 합에서는 Greedy와 구분되지 않고 (+0.9%p), 방사능에서만 +11.0%p [+6.2, +16.0]이다. | `2026-11-29_hybrid_confirm.md` |
| 고지대 감시를 더한 v2 판 | PPO v2와 ChainSurvival의 차이는 −2.4%p [−7.3, +2.4]로 구분되지 않는다. | `2026-11-30_v2_boards.md` |

자세한 경과와 해석은 CLAUDE.md 13장과 PROGRESS.md에 있다.

## 시나리오

모든 위험은 이름이 아니라 성질 5축(보이나, 모양, 움직임, 피해, 발생)의 조합으로 정의하고, 같은 엔진이 모든 시나리오를 처리한다.
에이전트 관측에는 시나리오 이름이나 위험 이름이 들어가지 않는다.

| 설정 이름 | 시나리오 | 판 | 1칸 | 역할 | 주요 위험 |
|---|---|---|---|---|---|
| `retreat` | 후퇴/전진 | 야외 256×256 | 10m | 학습 | 매복 적, 감시 구역·포격, 지뢰 띠, 드론 |
| `radiation` | 방사능 | 도시 256×256 | 10m | 학습 | 낙진, 고선량 구역, 2차 화재, 잔해 |
| `cqb` | 건물 통과 | 2~3층 집, 층당 32×32 | 1m | 학습 | 방 안·순찰 숨은 적 |
| `cbrn` | 화생방 | 야외 256×256 | 20m | 시험 | 화학·방사능 오염, 지뢰 띠, 숨은 적, 드론 |
| `urban` | 시가전 | 도시 256×256 | 3m | 시험 | 숨은 적, 높은 곳 감시, 폭발물, 잔해, 드론 |
| `fire` | 건물 화재 | 3~5층 건물, 층당 32×32 | 1m | 시험 | 불, 연기, 유독가스, 붕괴, 잠긴 문 |

- 학습·시험 분할은 [main_mixed.yaml](ariadne_nav/configs/splits/main_mixed.yaml)이다. 양쪽 모두 야외·도시·건물 판이 하나씩이고 군사·민간이 섞인다.
- 그 밖의 판:
  - 디버그 지뢰판 (`debug_minefield`, `debug_chain`, `debug_choke`)
  - 고지대 감시를 더한 v2 판 (`*_v2`)
  - PUBG 실제 경기로 만든 평가 전용 판 (`pubg_goal`)

## 비교한 방법

| 방법 | 하는 일 |
|---|---|
| Random | 후보 중간목표 중 아무거나 |
| Greedy | 위험이 없는 후보 중 목표에 가장 가까운 곳 |
| EscapeCount (k=1·2, v2, v4) | 그 후보로 갔을 때 남는 안전한 다음 선택지 수로 고름 |
| ChainSurvival (d0·d1) | 후보까지(d0), 또는 후보에서 목표까지 이어서(d1) 살아서 갈 가능성이 가장 높은 후보 |
| Oracle (신) | 숨은 위협과 앞으로의 위험 전개를 모두 아는 계획자. 점수 상한과 막다른 상태 판정에만 씀 |
| PPO | 후보 16개 중 하나를 고르는 정책을 학습 판에서 배움 (`stable-baselines3`) |

모든 방법은 같은 인터페이스(관측 → 후보 중간목표 선택 → 길찾기)를 쓴다. 규칙 기반 방법은 에이전트가 아는 정보만 쓴다.

## 폴더 구조

```
ariadne_nav/
  core/      판(레이어), 세계(틱 루프), 안전구역 일정, 합법 걸음 그래프, 길찾기, 신의 탐색
  terrain/   야외 지형, 도시 판(urban.py), 건물 층(building.py), 이동 비용
  hazards/   성질 기반 위험 모델, 배치 점수 지도, 길목 배치
  sensing/   시야(가시선), 믿음 지도 갱신
  agents/    비교 기준: random, greedy, escape_count*, chain_survival*, oracle
  env/       gymnasium 래퍼: 관측, 후보 중간목표, 보상
  rl/        PPO 학습 (정책, 혼합 학습 환경, 판 캐시)
  pubg/      PUBG 실제 경기 기록으로 만든 평가 판
  viz/       렌더링(지형·신·에이전트 보기), 갤러리, 에피소드 재생
  eval/      시드 관리, 지표, 실행기, 단계별 실험 스크립트(stepN*.py)
  configs/   common.yaml, scenarios/, splits/, rl/
scripts/     표·진단·PUBG 수집용 스크립트
tests/       pytest
docs/results/  실험 결과 원본 (보고서, CSV, 그림)
```

## 설치

Python 3.11 이상이 필요하다 (3.13으로 확인). Windows 기준 예시다.

```powershell
py -3.13 -m venv $env:USERPROFILE\ariadne-venv
& $env:USERPROFILE\ariadne-venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
pytest
```

PPO 학습·평가에는 torch GPU 빌드를 먼저 설치한 뒤 `pip install -r requirements-rl.txt`를 한다 (`run_pc_rl_setup.bat` 참고).

## 실행 예시

```python
from ariadne_nav.eval.runner import play

# 후퇴/전진 판(개발 시드 0)을 Greedy로 한 판 돌린다
episode, env, _ = play("retreat", "greedy", 0)
print(episode.outcome.name, episode.ticks)
```

```powershell
python -m ariadne_nav.viz.demo --size 64 --seed 1            # 판 그림
python -m ariadne_nav.eval.step4 --scenario retreat           # 규칙 방법 비교 (시험 판 200개)
python -m ariadne_nav.rl.train --config ppo_split --run-seed 0  # PPO 학습 (기준 모델 B 설정)
python docs/results/2026-11-24_freeze/check_freeze.py         # 고정한 규칙의 결과 재현 확인
```

결과는 `outputs/` 아래에 저장된다.

## 재현성 규칙

- 모든 무작위는 시드 하나에서 나눈 `numpy.random.Generator` 스트림만 쓴다.
- 위험의 전개는 에이전트 행동과 무관하게 미리 정해진다. 같은 시드면 어떤 방법을 넣어도 같은 위험을 겪는다.
- 개발 시드는 0~199다. 시험 판은 시나리오마다 900000~900199로 고정하고, 결과를 보고 판·설정을 고치지 않는다.
- 결과를 본 뒤 만든 규칙은 처음 쓰는 시드 범위(910000번대 이후)로 다시 잰다. 이미 쓴 범위는 CLAUDE.md 11장에 있다.

## 저장소에 없는 것

- `outputs/`: 학습한 모델 저장본, 판 캐시, 그림·GIF (약 15GB). 위 명령으로 다시 만든다.
- PUBG API 키와 내려받은 경기 기록. 수집 스크립트는 `scripts/pubg_collect.py`이고, 키는 환경 변수 `PUBG_API_KEY` 또는 `%USERPROFILE%\.ariadne\pubg_api_key.txt`에서 읽는다. 선수 이름과 계정 ID는 경기마다 가명으로 바꿔 저장한다.

## 남은 일

- H1 조건 실험 코드(`band_width_m`, `chain_d1t`, `h1_minefield.yaml`)는 아직 본 코드에 합치지 않았다. 사본이 [docs/results/2026-11-30_h1_code/](docs/results/2026-11-30_h1_code/)에 있다.
- 자체 대형 배틀로얄 최종 환경의 크기와 규칙은 미정이다.
