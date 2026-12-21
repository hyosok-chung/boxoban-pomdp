# Failure types

After every push, a Sokoban solver (`src/solver.py`) checks whether the level is still solvable. The first push that
makes it unsolvable is the cause action, and each failure is typed (`src/evaluate.py`):

| Type | Meaning |
|---|---|
| `dead_square`, `freeze` (Local) | the pushed box can never reach a target / some box off target is frozen |
| `target_fill`, `blocking` (Global) | a box on a target blocks the others / a passage is blocked or the required pushing order becomes impossible |
| Timeout | still solvable at the 120-step limit |

| | |
|---|---|
| Models | `models/ppo/5m`, `models/ppo_map/5m`, `models/ppo_map/20m` |
| Numbers | `python experiments/failure_types/report.py` |

**한국어.** 밀기마다 Solver로 해결 가능 여부를 판정해 처음 해결 불가능하게 만든 밀기(원인 행동)를 찾고, 실패를 Local /
Global로 나눕니다. 학습량 5M과 20M을 비교합니다.
