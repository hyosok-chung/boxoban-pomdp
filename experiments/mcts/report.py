"""MCTS (128 simulations) on the PPO + Map 5M network, and MCTS from the state right before PPO's Deadlock push.

    python experiments/mcts/report.py
"""
import json

import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from records import load, load_csv, show, show_boxes

HERE = Path(__file__).resolve().parent
GROUPS = [("G<=3", "Global notice 0-3"), ("G4-20", "Global notice 4-20"), ("G21+/never", "Global 21+/never"), ("Local", "Local")]


def gap(r, key):
    """Value of the best other action minus the value of PPO's Deadlock push."""
    edges = [x for x in r["edges"] if x[key] is not None and (key == "Q" or x["shortlist"])]
    push = next(x for x in edges if x["ppo"])
    return max(x[key] for x in edges if not x["ppo"]) - push[key]


def main():
    mcts = load_csv(HERE / "results" / "mcts128.csv")
    print("== MCTS: 128 simulations on the PPO + Map 5M network  (Unfiltered valid 5000-5399)")
    show("PPO + Map 5M", load("ppo_map/5m"))
    show("+ MCTS 128", mcts)
    rows = [json.loads(x) for x in open(HERE / "results" / "avoidance.jsonl", encoding="utf-8")]
    print("  Deadlock avoided at the state right before PPO's Deadlock push (30 states per group), 128 / 512 / 2048 sims:")
    for g, lab in GROUPS:
        av = []
        for s in (128, 512, 2048):
            sel = [r for r in rows if r["start"] == "A" and r["mode"] == f"one{s}" and r["group"] == g]
            av.append(f"{100 * sum(r['chosen'] == 'safe' for r in sel) / len(sel):.0f}%")   # safe = no Deadlock (Solver)
        sel = [r for r in rows if r["start"] == "A" and r["mode"] == "play128" and r["group"] == g]
        print(f"    {lab:20s} {' / '.join(av):16s} solved when played to the end: {100 * sum(r['outcome'] == 'S' for r in sel) / len(sel):.0f}%")
    aq = [json.loads(x) for x in open(HERE / "results" / "value_gap.jsonl", encoding="utf-8")]
    print("  value gap (best other action - Deadlock push), median: 1 step / 128 / 512 / 2048")
    for g, lab in GROUPS[:3]:
        v = [np.median([gap(r, "q1") for r in aq if r["group"] == g and r["sims"] == 128])]
        v += [np.median([gap(r, "Q") for r in aq if r["group"] == g and r["sims"] == s]) for s in (128, 512, 2048)]
        print(f"    {lab:20s} " + " / ".join(f"{x:+.2f}" for x in v))
    print("  share of levels with at least k boxes on targets:")
    show_boxes("MCTS", mcts)


if __name__ == "__main__":
    main()
