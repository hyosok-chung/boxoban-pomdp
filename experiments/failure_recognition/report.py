"""Failure recognition time and Advantage retention ratio: how many steps after the Deadlock push the Value network notices it, how much of the lambda = 1
advantage reaches the push, and training with lambda = 1.

    python experiments/failure_recognition/report.py
"""
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from records import advantage_at, kind, load, notice_delay, show, traces

BINS = [("0-3", 0, 3), ("4-10", 4, 10), ("11-20", 11, 20), ("21-40", 21, 40), ("41+/never", 41, None)]


def main():
    fat = [e for e in traces("ppo_map/5m", "", "_5400", "_5800", "_6200") if e["fatal_type"]]
    print("== Failure recognition time: steps until Value notices the Deadlock  (PPO + Map 5M, Unfiltered valid 5000-6599)")
    for k in ("Global", "Local"):
        ds = [d for d in (notice_delay(e) for e in fat if kind(e) == k) if d != "small"]
        g = [sum(d is not None and d <= 3 for d in ds), sum(d is not None and 3 < d <= 20 for d in ds),
             sum(d is None or d > 20 for d in ds)]
        print(f"  {k:6s} n={len(ds)}  0-3 step {100 * g[0] / len(ds):.0f}%  4-20 step {100 * g[1] / len(ds):.0f}%  "
              f"21+ / never {100 * g[2] / len(ds):.0f}%")

    print("\n== Advantage retention ratio: share of A_0(lambda=1) that reaches the Deadlock push, by notice time k*")
    for k in ("Global", "Local"):
        acc = {b[0]: [] for b in BINS}
        for e in fat:
            d = notice_delay(e)
            if kind(e) != k or d == "small":
                continue
            lab = next(b[0] for b in BINS if (d is None and b[2] is None) or (d is not None and b[1] <= d and (b[2] is None or d <= b[2])))
            f = e["fatal_index"]
            acc[lab].append((advantage_at(e, f, 0.95), advantage_at(e, f, 1.0)))
        print(f"  {k:6s} " + "  ".join(f"{lab} {100 * np.mean([a for a, _ in v]) / np.mean([b for _, b in v]):.0f}%"
                                       for lab, v in acc.items()))
    print("  lambda = 1 training:")
    show("PPO + Map 5M (lambda .95)", load("ppo_map/5m"))
    show("lambda = 1, 5M", load("ppo_map_lambda1/5m"))
    show("lambda = 1, 10M", load("ppo_map_lambda1/10m"))


if __name__ == "__main__":
    main()
