# 자취방 PC로 옮기기 (11/8 02시)

이 폴더는 연구실 PC 저장소의 커밋 `cb819ee`(Codex 수정본 합침)와 같은 코드다. git 기록 전체는 연구실 PC
(`C:\Users\CPS\OneDrive\Desktop\연속안전지대탐지`)에 남아 있다. 여기서는 새 저장소로 시작하고, 나중에 합친다.

## 들어 있는 것
- 코드, 설정, 테스트, 계획서(CLAUDE.md), 진행 기록(PROGRESS.md), 결과(docs/results)
- 학습 판 캐시 전부: `outputs/rl/board_cache/` 학습 판 15,000개(시나리오마다 5,000) + 검증 판 300개(시나리오마다 100).
  못 만든 판 0. 연구실 PC에서 재생한 판 60개가 진짜 판과 같음을 확인했다. 엔진 지문 b1d023aa.

## 다음 할 일 (Step 5 PPO)
1. 파이썬 3.13 가상환경을 OneDrive 밖에 만들고 `pip install -r requirements.txt`
2. torch GPU 빌드(CUDA 12.x) 설치 → `pip install stable-baselines3 sb3-contrib` (gymnasium·numpy 버전이 바뀌지 않게 고정)
3. 전체 테스트 + 판 지문 비교 (연구실 PC Windows 지문과 같은지: scripts/board_fingerprint.py)
4. 캐시는 다 들어 있다. 같은 엔진 지문인지 `python -m ariadne_nav.rl.board_cache verify --role train --count 20`으로 확인한다
5. `python -m ariadne_nav.rl.train --run-seed 0 --pilot` 로 속도를 잰 뒤 본 학습 길이를 정한다
