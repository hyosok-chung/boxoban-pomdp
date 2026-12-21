"""Partial observability: the full 10x10 view (Full Map), and the optimistic fill of unseen cells (optimistic_fill.py).

    python experiments/partial_observability/report.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from records import load, outcome, show

HERE = Path(__file__).resolve().parent


def main():
    ppo_map, full = load("ppo_map/5m"), load("full_map/5m")
    print("== Partial observability  (Unfiltered valid 5000-5399)")
    show("Full Map 5M (10x10 view)", full)
    print(f"  Global share of levels: PPO + Map {outcome(ppo_map)['global'] / 4:.1f}%   "
          f"Full Map {outcome(full)['global'] / 4:.1f}%")
    fills = [json.loads(x) for x in open(HERE / "results" / "optimistic_fill.jsonl", encoding="utf-8")]
    for k in ("Local", "Global"):
        rows = [r for r in fills if r["kind"] == k]
        c = sum(r["opt_after_border"] for r in rows)
        print(f"  {k:6s} verdict changes when unseen cells are filled optimistically: {c}/{len(rows)} ({100 * c / len(rows):.0f}%)")


if __name__ == "__main__":
    main()
