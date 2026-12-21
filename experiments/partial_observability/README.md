# Partial observability

Two checks of how much the failures depend on unseen cells:

1. **Full Map**: a model that sees the whole 10×10 board (`models/full_map/5m`).
2. **Optimistic fill** (`optimistic_fill.py`): the agent's Map just before each Deadlock push of PPO + Map 5M is
   filled in the most favorable way (unknown cells -> floor, outer ring -> wall, unknown inner cells may be targets
   if fewer than 4 are known, unseen boxes left out), and the solver checks the state after the push again.

| | |
|---|---|
| Models | `models/ppo_map/5m`, `models/full_map/5m` |
| Run | `python experiments/partial_observability/optimistic_fill.py` -> `results/optimistic_fill.jsonl` (needs the levels) |
| Numbers | `python experiments/partial_observability/report.py` |

**한국어.** 맵 전체를 보는 모델(Full Map)과, Deadlock 직전 Map의 미관측 칸을 가장 유리하게 채워 다시 판정하는
실험으로 실패가 미관측 칸에 얼마나 달려 있는지 확인합니다.
