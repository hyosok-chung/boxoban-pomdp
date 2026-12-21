# Failure recognition time · Advantage retention ratio

Uses the Value of PPO + Map 5M at every decision of 1,600 recorded episodes (`models/ppo_map/5m/value_trace*.jsonl.gz`,
made by `src/value_trace.py`):

- **failure recognition time** (notice delay): steps after the Deadlock push until V - G (5-point smoothed) falls to half its value at the push;
- **Advantage retention ratio**: share of the λ = 1 advantage that reaches the Deadlock push, by notice delay;
- **training with λ = 1** (`models/ppo_map_lambda1/5m`, `10m`).

| | |
|---|---|
| Models | `models/ppo_map/5m`, `models/ppo_map_lambda1/5m`, `models/ppo_map_lambda1/10m` |
| Numbers | `python experiments/failure_recognition/report.py` |

**한국어.** 기록된 에피소드 1,600개의 결정마다 가치 신경망의 Value를 이용해, Deadlock을 인식하는 시점과 원인 행동에
반영되는 λ = 1 advantage의 비율을 계산하고 λ = 1 학습 결과와 비교합니다.
