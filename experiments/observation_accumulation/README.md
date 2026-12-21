# Observation accumulation

PPO that sees only the latest 7×7 view, against PPO + Map, where every observation is accumulated into a map of the
level (`BeliefState` in `src/env.py`).

| | |
|---|---|
| Models | `models/ppo/5m`, `models/ppo_map/5m` |
| Numbers | `python experiments/observation_accumulation/report.py`: outcome per model, share of levels with at least k boxes on targets |

**한국어.** 최신 7×7 시야만 보는 PPO와, 관측을 맵에 누적하는 PPO + Map을 비교합니다.
