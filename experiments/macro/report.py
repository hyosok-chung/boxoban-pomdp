"""Macro: one decision = a move to a cell or a push (executed with BFS), against 1-step Macro and PPO + Map.

    python experiments/macro/report.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from records import load, reflection, show, show_boxes, traces

MODELS = [("PPO + Map 5M", "ppo_map/5m"), ("Macro step 5M", "macro_step/5m"), ("Macro decision 5M", "macro_decision/5m"),
          ("Macro step 20M", "macro_step/20m"), ("1-step Macro 5M", "macro_1step/5m")]


def main():
    d = {m: load(m) for _, m in MODELS}
    print("== Macro  (Unfiltered valid 5000-5399)")
    for lab, m in MODELS:
        show(lab, d[m])
    for lab, m in (("PPO + Map 5M", "ppo_map/5m"), ("Macro step 5M", "macro_step/5m"), ("1-step Macro 5M", "macro_1step/5m")):
        s = d[m][d[m].solved == 1]
        print(f"  solved levels, median   {lab:16s} decisions {s.decisions.median():5.0f}   steps {s.steps.median():5.0f}")
    print(f"  A_0 retention at the Global push:  PPO + Map {reflection(traces('ppo_map/5m')):.0f}%   "
          f"Macro step {reflection(traces('macro_step/5m'), macro=True):.0f}%   "
          f"Macro decision {reflection(traces('macro_decision/5m'), macro=True, per_decision=True):.0f}%")
    print("  share of levels with at least k boxes on targets:")
    show_boxes("Macro step", d["macro_step/5m"])


if __name__ == "__main__":
    main()
