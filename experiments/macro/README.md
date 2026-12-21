# Macro

One decision is a move to a cell or a push, executed with BFS on the Map (`--action-scope macro` in `src/ppo.py`).
Variants: the GAE trace decays by λᵈ (`macro_step/5m`) or by λ once per decision (`macro_decision/5m`), 20M steps
(`macro_step/20m`), and 1-step Macro, which keeps the action form but moves one step per decision (`macro_1step/5m`).
"Macro" in the main README is `macro_step/5m`.

| | |
|---|---|
| Models | `models/ppo_map/5m`, `models/macro_step/5m`, `models/macro_step/20m`, `models/macro_decision/5m`, `models/macro_1step/5m` |
| Numbers | `python experiments/macro/report.py`: outcome, decisions and steps of solved levels, A₀ retention at the Global push |

**한국어.** 결정 한 번이 칸 이동 또는 밀기이고 BFS로 실행하는 모델입니다. 행동 방식은 그대로 두고 결정마다 1 step만
이동하는 1-step Macro와 비교합니다. 최상위 README의 "Macro"는 `macro_step/5m`입니다.
