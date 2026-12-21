# Models

One folder per model and training length. All models use seed 0.

| Folder | Model | Train (`python ...`) |
|---|---|---|
| `ppo/5m` | PPO (latest 7×7 view) | `src/ppo.py --observation view` |
| `ppo_map/5m` | PPO + Map | `src/ppo.py` |
| `ppo_map/20m` | PPO + Map, 20M steps | `src/ppo.py --total-primitive-steps 20000000` |
| `ppo_map_lambda1/5m` | PPO + Map, λ = 1 | `src/ppo.py --gae-lambda 1.0` |
| `ppo_map_lambda1/10m` | PPO + Map, λ = 1, continued to 10M | `src/ppo.py --gae-lambda 1.0 --checkpoint models/ppo_map_lambda1/5m/checkpoints/final.pt --total-primitive-steps 10000000 --entropy-anneal-steps 5000000` |
| `full_map/5m` | Full Map (10×10 view) | `src/ppo.py --observation full` |
| `macro_step/5m` | Macro, λ per step (λᵈ) | `src/ppo.py --action-scope macro` |
| `macro_step/20m` | Macro, λ per step, 20M steps | `src/ppo.py --action-scope macro --total-primitive-steps 20000000` |
| `macro_decision/5m` | Macro, λ per decision | `src/ppo.py --action-scope macro --gae-decay per-decision` |
| `macro_1step/5m` | 1-step Macro | `src/ppo.py --action-scope macro --one-step-macro` |

Every folder holds:

| File | Contents |
|---|---|
| `config.json` | every option of the training run |
| `training_log.csv`, `validation_log.csv` | training and validation metrics, one row per 1M steps |
| `eval.csv` | per-level outcome on Unfiltered valid 5000-5399 (`src/evaluate.py`) |
| `checkpoints/final.pt` | weights, from `weights.zip` on the Releases page |

`ppo_map/5m` also keeps the actions of its evaluated episodes (`actions*.jsonl`), their Value traces
(`value_trace*.jsonl.gz`, `src/value_trace.py`) and three more evaluation sets (`*_5400`, `*_5800`, `*_6200`:
levels 5400-6599). `macro_step/5m` and `macro_decision/5m` keep a Value trace too.

A new training run writes to `runs/<time>_ppo_seed0/`.
