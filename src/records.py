"""Reading the stored records for experiments/*/report.py: outcome tables from eval CSVs, metrics from value traces.

No network and no levels needed.
"""
import gzip
import json
import numpy as np
import pandas as pd

from paths import MODELS

LOCAL, GLOBAL = {"dead_square", "freeze"}, {"blocking", "target_fill"}
GAMMA, SMALL = 0.99, 0.25


# ---------------------------------------------------------------- outcomes
def load(model):
    """Per-level outcome of models/<model>/eval.csv (Unfiltered valid 5000-5399)."""
    return load_csv(MODELS / model / "eval.csv")


def load_csv(path):
    d = pd.read_csv(path)
    d = d[(d.level_idx >= 5000) & (d.level_idx < 5400)]
    assert len(d) == 400 and d.level_idx.is_unique, path
    return d


def outcome(d):
    n = len(d)
    s = int(d.solved.sum())
    loc = int(d.fatal_type.isin(LOCAL).sum())
    glo = int(d.fatal_type.isin(GLOBAL).sum())
    return {"solved": s, "timeout": n - s - loc - glo, "local": loc, "global": glo}


def show(label, d):
    o = outcome(d)
    print(f"  {label:24s} solved {o['solved']:3d} ({o['solved'] / 4:5.1f}%)  timeout {o['timeout']:3d}  "
          f"Local {o['local']:3d}  Global {o['global']:3d}")


def show_boxes(label, d):
    """Share of levels with at least k boxes on targets at some point."""
    print(f"  {label:14s} " + "  ".join(f"k>={j} {100 * (d.on_target_max >= j).mean():5.1f}%" for j in (1, 2, 3, 4)))


# ---------------------------------------------------------------- value traces (src/value_trace.py)
def traces(model, *parts):
    """Episodes of models/<model>/value_trace{part}.jsonl.gz (part "" = levels 5000-5399, "_5400" = 5400-5799, ...)."""
    return [json.loads(line) for part in (parts or ("",))
            for line in gzip.open(MODELS / model / f"value_trace{part}.jsonl.gz", "rt", encoding="utf-8")]


def rewards(e):
    """Environment reward per decision: +1 new best on target, +0.3 re-placed, -0.3 removed, -0.003 per decision,
    +3 solved."""
    r, best, prev = [], 0, 0
    for i, d in enumerate(e["decisions"]):
        a, x = d["on_target"], -0.003
        if a > prev:
            if a > best:
                x += 1.0 * (a - prev); best = a
            else:
                x += 0.3 * (a - prev)
        elif a < prev:
            x -= 0.3 * (prev - a)
        if e["solved"] and i == len(e["decisions"]) - 1:
            x += 3.0
        r.append(x); prev = a
    return np.array(r)


def smooth5(a):
    return np.convolve(np.pad(a, 2, mode="edge"), np.ones(5) / 5, mode="valid")


def durations(e, macro):
    if not macro:
        return np.ones(len(e["decisions"]))
    steps = np.array([d["steps_after"] for d in e["decisions"]])
    return np.maximum(1, np.diff(np.concatenate([[0], steps])))


def returns(r, dur):
    g = np.zeros(len(r) + 1)
    for t in range(len(r) - 1, -1, -1):
        g[t] = r[t] + GAMMA ** dur[t] * g[t + 1]
    return g


def advantage_at(e, f, lam, macro=False, per_decision=False):
    """GAE advantage of decision f.  Step models: duration 1.  Macro: discount gamma^d, trace lambda^d (training
    default) or lambda once per decision (per_decision)."""
    v = np.array([d["v"] for d in e["decisions"]]); r = rewards(e); dur = durations(e, macro)
    delta = r + GAMMA ** dur * np.append(v[1:], 0.0) - v
    acc = 0.0
    for t in range(len(r) - 1, f - 1, -1):
        decay = lam if (per_decision or not macro) else lam ** dur[t]
        acc = delta[t] + (GAMMA ** dur[t] * decay * acc if t < len(r) - 1 else 0.0)
    return acc


def notice_delay(e, macro=False):
    """Steps after the Deadlock push until V - G (5-point smoothed) falls to half its value at the push.
    'small' = V was already close (gap < 0.25) at the push; None = never within the episode."""
    v = np.array([d["v"] for d in e["decisions"]]); r = rewards(e)
    o = smooth5(v - returns(r, durations(e, macro))[:-1]); f = e["fatal_index"]; gap = o[f]
    if gap < SMALL:
        return "small"
    t = next((i for i in range(f + 1, len(o)) if o[i] <= gap / 2), None)
    return None if t is None else t - f


def kind(e):
    return "Global" if e["fatal_type"] in GLOBAL else "Local"


def reflection(eps, macro=False, per_decision=False):
    """Mean A_0(lambda = 0.95) / mean A_0(lambda = 1) at the Global Deadlock push."""
    p = [(advantage_at(e, e["fatal_index"], 0.95, macro, per_decision), advantage_at(e, e["fatal_index"], 1.0, macro, per_decision))
         for e in eps if e["fatal_type"] in GLOBAL and notice_delay(e, macro) != "small"]
    p = np.array(p)
    return 100 * p[:, 0].mean() / p[:, 1].mean()
