# Failure Recognition in Partially Observable Boxoban

Learning behavior from reward alone is known to be hard in long-horizon environments with partial observability and irreversibility.
On Boxoban, this study shows that the failures of model-free reinforcement learning stem not from the decay of the learning signal but from the value network's inability to recognize failure.
Search (MCTS) compensates for this and raises the solve rate from 28.5% to 68.0%, but the dependence on the learned value network remains a limitation.

Portfolio (Korean): [`Portfolio_Hyosok_Chung.pdf`](Portfolio_Hyosok_Chung.pdf)

## Results

| Model | Solved | Global failures |
| --- | --- | --- |
| PPO | 17.5% | 42.0% |
| PPO + Map | 28.5% | 34.2% |
| PPO + Map 20M | 52.5% | 33.5% |
| Macro | 57.5% | 29.2% |
| PPO + Map + MCTS | 68.0% | 22.5% |

**Evaluation**
- Unfiltered valid 5000–5399 (400 levels), seed 0
- All models are trained for 5M steps unless noted otherwise

## Experiments

| Experiment | Purpose | Portfolio | Folder |
| --- | --- | --- | --- |
| Failure types | Classify the remaining failures | 02 | [`failure_types`](experiments/failure_types) |
| Failure recognition time · Advantage retention ratio | Check whether learning-signal decay causes the failures | 03–04 | [`failure_recognition`](experiments/failure_recognition) |
| Macro | Check whether a higher Advantage retention ratio reduces Global failures | 05 | [`macro`](experiments/macro) |
| MCTS | Check whether search can recognize failures in advance | 06 | [`mcts`](experiments/mcts) |
| Partial observability | Check whether missing information causes the failures | A1 | [`partial_observability`](experiments/partial_observability) |
| Observation accumulation | Check the effect of accumulated observations (Map) | A1 | [`observation_accumulation`](experiments/observation_accumulation) |

**Failure types**
- Timeout: still solvable at the 120-step limit
- Local: the pushed box can no longer reach a target, or a box off target is frozen
- Global: a box on a target blocks the others, or a passage is blocked or the required pushing order becomes impossible

Reproduce experiment metrics: `python experiments/<folder>/report.py`

## Structure

| Folder | Contents |
| --- | --- |
| `src/` | Shared code (environment, PPO, evaluation, solver, MCTS) |
| `models/` | Per-model configs, training logs, and per-level evaluations (training commands: [`models/README.md`](models/README.md), weights: `weights.zip` in Releases) |
| `experiments/` | Analysis code and records for each experiment |

---

## 한국어

부분 관측과 비가역성이 존재하는 긴 궤적 환경에서는 보상만으로 행동을 학습하기 어렵다고 알려져 있다.
이 연구는 Boxoban에서 Model-free 강화학습의 실패 원인이 학습 신호 감쇠가 아닌 가치 신경망의 실패 인식 능력 부족에 있음을 확인했다.
탐색(MCTS)으로 이를 보완해 해결률을 28.5%에서 68.0%까지 높였으나 학습된 가치 신경망에 의존한다는 한계가 남아 있다.

포트폴리오: [`Portfolio_Hyosok_Chung.pdf`](Portfolio_Hyosok_Chung.pdf)

### 결과

| 모델 | 해결률 | Global 실패 |
| --- | --- | --- |
| PPO | 17.5% | 42.0% |
| PPO + Map | 28.5% | 34.2% |
| PPO + Map 20M | 52.5% | 33.5% |
| Macro | 57.5% | 29.2% |
| PPO + Map + MCTS | 68.0% | 22.5% |

**평가**
- Unfiltered valid 5000–5399 (400개 레벨), seed 0
- 표시가 없는 모델의 학습량은 5M

### 실험

| 실험 | 내용 | 포트폴리오 | 폴더 |
| --- | --- | --- | --- |
| 실패 유형 분류 | 남은 실패가 어떤 유형인지 분류 | 02 | [`failure_types`](experiments/failure_types) |
| 실패 인식 시점 · Advantage 반영 비율 | 학습 신호 감쇠가 실패 원인인지 확인 | 03–04 | [`failure_recognition`](experiments/failure_recognition) |
| Macro | 반영 비율을 높이면 Global이 줄어드는지 확인 | 05 | [`macro`](experiments/macro) |
| MCTS | 탐색으로 실패를 미리 인식할 수 있는지 확인 | 06 | [`mcts`](experiments/mcts) |
| 부분 관측 | 정보 부족이 실패 원인인지 확인 | A1 | [`partial_observability`](experiments/partial_observability) |
| 관측 누적 | 관측 누적(Map)의 효과 확인 | A1 | [`observation_accumulation`](experiments/observation_accumulation) |

**실패 유형**
- 시간 초과: 해결 가능하지만 120 step 제한에 걸린 경우
- Local: 민 상자가 목표에 도달할 수 없거나 목표 밖 상자가 고정된 경우
- Global: 상자를 목표에 올렸지만 나머지를 막거나 길목·순서가 막힌 경우

실험별 수치: `python experiments/<폴더>/report.py`

### 구조

| 폴더 | 내용 |
| --- | --- |
| `src/` | 공용 코드 (환경, PPO, 평가 · Solver, MCTS) |
| `models/` | 모델별 설정, 학습 기록, 레벨별 평가 결과 (학습 명령: [`models/README.md`](models/README.md)) |
| `experiments/` | 실험별 분석 코드와 기록 |
