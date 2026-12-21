"""Failure types: Solved / Timeout / Local / Global per model, and with 4x more training (20M steps).

    python experiments/failure_types/report.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from records import load, show


def main():
    print("== Failure types  (Unfiltered valid 5000-5399)")
    show("PPO 5M", load("ppo/5m"))
    show("PPO + Map 5M", load("ppo_map/5m"))
    show("PPO + Map 20M", load("ppo_map/20m"))


if __name__ == "__main__":
    main()
