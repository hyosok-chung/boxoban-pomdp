# MCTS

MCTS on the frozen PPO + Map 5M network: the policy is the prior, the value the leaf value (`src/mcts.py`).

| File | Contents |
|---|---|
| `results/mcts128.csv` | per-level outcome of MCTS 128 on Unfiltered valid 5000-5399 (`python src/mcts.py --model ppo_map/5m --out mcts128.csv`) |
| `avoidance.py` -> `results/avoidance.jsonl` | from 120 states right before a Deadlock push of PPO (and 3 decisions earlier): the action MCTS picks (128 / 512 / 2048 simulations), and play to the end with 128 |
| `value_gap_1step.py` -> `results/value_gap_1step.jsonl` | one-step value r + γᵈ V(s') of every action at those states |
| `value_gap.py` -> `results/value_gap.jsonl` | Q of every action after MCTS at those states |
| `report.py` | `python experiments/mcts/report.py` |

The three scripts run on the CPU and need the weights and the levels; `value_gap.py` reads the other two records.

**한국어.** PPO + Map 5M 신경망 위의 MCTS(정책 = prior, 가치 = leaf value)입니다. PPO가 Deadlock을 만들기 직전 상태
120개에서 MCTS가 고르는 행동, 끝까지 진행한 결과, 행동별 가치를 기록합니다.
