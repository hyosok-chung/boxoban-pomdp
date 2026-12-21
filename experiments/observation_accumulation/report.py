"""Observation accumulation: PPO (latest 7x7 view only) vs PPO + Map (accumulated observations).

    python experiments/observation_accumulation/report.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from records import load, show, show_boxes


def main():
    ppo, ppo_map = load("ppo/5m"), load("ppo_map/5m")
    print("== Observation accumulation: PPO vs PPO + Map  (Unfiltered valid 5000-5399)")
    show("PPO 5M", ppo)
    show("PPO + Map 5M", ppo_map)
    print("  share of levels with at least k boxes on targets:")
    show_boxes("PPO", ppo)
    show_boxes("PPO + Map", ppo_map)


if __name__ == "__main__":
    main()
